"""
main.py — 협업형 목차 작성 멀티에이전트 FastAPI 서버 (Google Cloud Run 배포용)
- same-folder-py-import: models, utils, tools, outline_agent 명시적 import
- gas-python-startup-link: /health 엔드포인트 및 GAS 도메인 CORS 설정
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from models import Task
from outline_agent import OUTLINE_GRAPH_MERMAID, build_outline_graph
from utils import get_outline

load_dotenv()

app = FastAPI(title="Collaborative Outline Multi-Agent Server", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://script.google.com",
        "https://script.googleusercontent.com",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

outline_graph = build_outline_graph()


class StartRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=200)
    thread_id: Optional[str] = None


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=100)
    feedback: str = Field(..., min_length=1, max_length=1000)
    approve: bool = False


def _format_response(thread_id: str, res: Dict[str, Any]) -> Dict[str, Any]:
    tasks_raw = res.get("tasks", [])
    tasks_json: List[Dict[str, Any]] = []
    for t in tasks_raw:
        tasks_json.append(t.to_dict() if isinstance(t, Task) else dict(t))
    last_msg = ""
    if res.get("messages"):
        last_msg = str(res["messages"][-1].content)
    return {
        "ok": True,
        "thread_id": thread_id,
        "topic": res.get("topic", ""),
        "outline": res.get("outline", ""),
        "is_approved": bool(res.get("is_approved", False)),
        "revision_count": int(res.get("revision_count", 0)),
        "message": last_msg,
        "tasks": tasks_json,
        "mermaid": OUTLINE_GRAPH_MERMAID,
    }


@app.get("/")
def root():
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    return {
        "service": "Collaborative Outline Multi-Agent Server",
        "status": "running",
        "gemini_api_key_configured": len(api_key) > 10,
        "revision": os.getenv("K_REVISION", "local"),
    }


@app.get("/health")
def health_check():
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    return {
        "status": "healthy" if len(api_key) > 10 else "healthy_no_key",
        "gemini_api_key_configured": len(api_key) > 10,
        "tavily_api_key_configured": bool((os.getenv("TAVILY_API_KEY") or "").strip()),
        "revision": os.getenv("K_REVISION", "local"),
        "mermaid": OUTLINE_GRAPH_MERMAID,
    }


@app.post("/start")
def start_session(req: StartRequest):
    """새 세션(thread_id)으로 주제 분석·웹/벡터 검색·1차 목차 초안을 생성한다."""
    thread_id = (req.thread_id or f"outline_{uuid.uuid4().hex[:8]}").strip()
    config = {"configurable": {"thread_id": thread_id}}
    topic = req.topic.strip()

    try:
        res = outline_graph.invoke(
            {
                "messages": [HumanMessage(content=topic)],
                "tasks": [],
                "topic": topic,
                "outline": "",
                "is_approved": False,
                "revision_count": 0,
                "current_path": f"./outputs/{thread_id}",
                "next_agent": "",
                "search_summary": "",
            },
            config=config,
        )
        return _format_response(thread_id, res)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/resume")
@app.post("/chat")
def resume_session(req: ResumeRequest):
    """기존 thread_id 세션에 사용자 피드백을 반영해 목차를 수정하거나 최종 확정·저장한다."""
    config = {"configurable": {"thread_id": req.thread_id.strip()}}
    fb = "최종 승인 및 저장해 주세요." if req.approve else req.feedback.strip()

    try:
        update_payload: Dict[str, Any] = {"messages": [HumanMessage(content=fb)]}
        if req.approve:
            update_payload["is_approved"] = True
        res = outline_graph.invoke(update_payload, config=config)
        return _format_response(req.thread_id.strip(), res)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/outline/{thread_id}")
def read_saved_outline(thread_id: str):
    return {
        "ok": True,
        "thread_id": thread_id,
        "outline": get_outline(f"./outputs/{thread_id}"),
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
