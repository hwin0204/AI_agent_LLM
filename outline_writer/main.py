"""
main.py — 7-노드 협업형 목차 작성 LangGraph FastAPI 서버 (Google Cloud Run 배포용)
- 엔드포인트:
  GET  /health
  GET  /graph
  POST /rag/ingest
  GET  /rag/chunks
  POST /chat  (및 호환용 /start, /resume)
  GET  /state/{thread_id}
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field

from book_writer import CURRENT_PATH, GRAPH_SCHEMA, build_graph
from models import Task
from tools import documents_to_chroma, get_chroma_chunks_summary, load_web_page
from utils import get_outline

load_dotenv()

app = FastAPI(title="7-Node Collaborative Outline LangGraph Server", version="2.0.0")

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

memory = MemorySaver()
book_graph = build_graph(checkpointer=memory)
session_snapshots: Dict[str, Dict[str, Any]] = {}


class IngestRequest(BaseModel):
    title: Optional[str] = Field(default="외부 참고 자료")
    url: Optional[str] = Field(default=None)
    content: Optional[str] = Field(default=None)


class ChatRequest(BaseModel):
    message: Optional[str] = Field(default=None, max_length=1200)
    topic: Optional[str] = Field(default=None, max_length=300)
    feedback: Optional[str] = Field(default=None, max_length=1200)
    thread_id: Optional[str] = Field(default=None)
    approve: bool = False


def _serialize_tasks(tasks: List[Any]) -> List[Dict[str, Any]]:
    return [t.to_dict() if isinstance(t, Task) else dict(t) for t in (tasks or [])]


@app.get("/")
def root():
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    return {
        "service": "7-Node Collaborative Outline LangGraph Server",
        "status": "running",
        "gemini_api_key_configured": len(api_key) > 10,
        "revision": os.getenv("K_REVISION", "local"),
    }


@app.get("/health")
def health_check():
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    chunks = get_chroma_chunks_summary(limit=1)
    return {
        "status": "healthy" if len(api_key) > 10 else "healthy_no_key",
        "gemini_api_key_configured": len(api_key) > 10,
        "revision": os.getenv("K_REVISION", "local"),
        "document_count": chunks["document_count"],
        "chunk_count": chunks["chunk_count"],
        "embedding_dim": chunks["embedding_dim"],
    }


@app.get("/graph")
def get_graph_schema():
    return {"ok": True, "graph": GRAPH_SCHEMA}


@app.get("/rag/chunks")
def list_rag_chunks():
    summary = get_chroma_chunks_summary(limit=30)
    summary["ok"] = True
    return summary


@app.post("/rag/ingest")
def ingest_rag(req: IngestRequest):
    """외부 참고 문서 텍스트 또는 웹 URL을 ChromaDB에 인덱싱한다."""
    text = (req.content or "").strip()
    source = (req.url or "").strip() or f"manual://{req.title or 'doc'}"
    title = (req.title or source).strip()

    if req.url and not text:
        text = load_web_page(req.url.strip())
    if not text:
        raise HTTPException(status_code=400, detail="적재할 텍스트 또는 접근 가능한 URL을 입력해 주세요.")

    doc = Document(page_content=text, metadata={"title": title, "source": source})
    added = documents_to_chroma([doc], chunk_size=1000, chunk_overlap=100)
    summary = get_chroma_chunks_summary(limit=30)
    summary["ok"] = True
    summary["added_chunks"] = added
    return summary


@app.post("/chat")
@app.post("/start")
@app.post("/resume")
def chat_turn(req: ChatRequest):
    """7-노드 LangGraph를 .stream()으로 실행해 단계별 핸드오프·공유 내용·목차를 반환한다."""
    thread_id = (req.thread_id or f"toc_{uuid.uuid4().hex[:8]}").strip()
    user_text = (req.message or req.topic or req.feedback or "").strip()
    if req.approve and not user_text:
        user_text = "최종 목차를 승인하고 저장해 주세요."
    if not user_text:
        raise HTTPException(status_code=400, detail="주제 또는 피드백 메시지를 입력해 주세요.")

    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 24}
    is_new = thread_id not in session_snapshots

    input_payload: Dict[str, Any]
    if is_new:
        input_payload = {
            "messages": [HumanMessage(content=user_text)],
            "task_history": [],
            "references": {"queries": [], "docs": []},
            "user_request": "",
            "ai_recommendation": "",
            "review_feedback": "",
            "supervisor_call_count": 0,
            "strategist_system_prompt": "",
            "is_approved": bool(req.approve),
        }
    else:
        input_payload = {"messages": [HumanMessage(content=user_text)]}
        if req.approve:
            input_payload["is_approved"] = True

    execution_steps: List[Dict[str, Any]] = []
    step_no = 0
    t_prev = time.perf_counter()

    try:
        for event in book_graph.stream(input_payload, config=config):
            for node_name, node_out in event.items():
                step_no += 1
                elapsed_ms = int((time.perf_counter() - t_prev) * 1000)
                t_prev = time.perf_counter()
                shared_text = ""
                if isinstance(node_out, dict) and node_out.get("messages"):
                    shared_text = str(node_out["messages"][-1].content)[:500]
                execution_steps.append(
                    {
                        "step": step_no,
                        "node": node_name,
                        "elapsed_ms": elapsed_ms,
                        "shared_context": shared_text,
                        "review_feedback": node_out.get("review_feedback", "") if isinstance(node_out, dict) else "",
                    }
                )

        final_state_snap = book_graph.get_state(config).values
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    outline_text = get_outline(CURRENT_PATH)
    tasks_json = _serialize_tasks(final_state_snap.get("task_history", []))
    last_msg = ""
    if final_state_snap.get("messages"):
        last_msg = str(final_state_snap["messages"][-1].content)

    response_data = {
        "ok": True,
        "thread_id": thread_id,
        "user_request": final_state_snap.get("user_request", ""),
        "ai_recommendation": final_state_snap.get("ai_recommendation", ""),
        "review_feedback": final_state_snap.get("review_feedback", ""),
        "is_approved": bool(final_state_snap.get("is_approved", False)),
        "outline": outline_text,
        "message": last_msg,
        "task_history": tasks_json,
        "tasks": tasks_json,
        "execution_steps": execution_steps,
        "graph": GRAPH_SCHEMA,
    }
    session_snapshots[thread_id] = response_data
    return response_data


@app.get("/state/{thread_id}")
def get_session_state(thread_id: str):
    if thread_id not in session_snapshots:
        raise HTTPException(status_code=404, detail="해당 thread_id 세션이 없습니다.")
    return session_snapshots[thread_id]


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
