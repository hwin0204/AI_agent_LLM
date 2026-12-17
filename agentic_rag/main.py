"""
main.py — 서울시 계획 Agentic RAG FastAPI 서버 (Google Cloud Run 배포용)
- same-folder-py-import: 같은 폴더의 rag_engine.py 모듈 명시적 import
- gas-python-startup-link: /health 엔드포인트 및 GAS 도메인 CORS 설정
"""

from __future__ import annotations

import base64
import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_engine import MERMAID_GRAPH, AgenticRagRunner, SeoulPlanVectorStore

load_dotenv()

app = FastAPI(title="Seoul Plan Agentic RAG Server", version="1.1.0")

# GAS 출처 및 일반 브라우저 CORS 설정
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

vector_store = SeoulPlanVectorStore()
rag_runner = AgenticRagRunner(vector_store)


class TextIngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=150)
    content: Optional[str] = Field(default="")
    pdf_base64: Optional[str] = Field(default=None, description="GAS에서 업로드한 Base64 PDF 문자열")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=600)


@app.get("/")
def root():
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    return {
        "service": "Seoul Plan Agentic RAG Server",
        "status": "running",
        "gemini_api_key_configured": len(api_key) > 10,
        "revision": os.getenv("K_REVISION", "local"),
    }


@app.get("/health")
def health_check(response: Response):
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    has_key = len(api_key) > 10
    stats = vector_store.stats()
    return {
        "status": "healthy" if has_key else "healthy_no_key",
        "gemini_api_key_configured": has_key,
        "revision": os.getenv("K_REVISION", "local"),
        "vectorstore": "ChromaDB",
        "document_count": stats["document_count"],
        "chunk_count": stats["chunk_count"],
        "mermaid": MERMAID_GRAPH,
    }


@app.get("/api/rag/status")
def rag_status():
    stats = vector_store.stats()
    stats["ok"] = True
    stats["mermaid"] = MERMAID_GRAPH
    return stats


@app.post("/api/rag/ingest")
def ingest_json(req: TextIngestRequest):
    """GAS UrlFetchApp용: PDF(Base64) 또는 텍스트 자료를 받아 청크 분할 후 ChromaDB에 적재."""
    try:
        if req.pdf_base64:
            raw_b64 = req.pdf_base64.split(",")[-1].strip()
            pdf_bytes = base64.b64decode(raw_b64)
            text = vector_store.extract_pdf_text(pdf_bytes)
            meta = vector_store.ingest_text(title=req.title, raw_text=text, source_type="pdf")
        else:
            meta = vector_store.ingest_text(title=req.title, raw_text=req.content or "", source_type="text")
        stats = vector_store.stats()
        return {"ok": True, "ingested": meta, "stats": stats}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/rag/ingest-pdf")
async def ingest_pdf_multipart(file: UploadFile = File(...), title: Optional[str] = Form(default=None)):
    """직접 Multipart PDF 업로드 엔드포인트."""
    try:
        pdf_bytes = await file.read()
        text = vector_store.extract_pdf_text(pdf_bytes)
        doc_title = (title or file.filename or "서울시_계획_문서.pdf").strip()
        meta = vector_store.ingest_text(title=doc_title, raw_text=text, source_type="pdf")
        return {"ok": True, "ingested": meta, "stats": vector_store.stats()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/rag/clear")
def clear_rag():
    vector_store.clear()
    return {"ok": True, "stats": vector_store.stats()}


@app.post("/api/rag/query")
def query_rag(req: QueryRequest):
    """LangGraph Agentic RAG 실행: route_question -> (retrieve -> grade_documents -> generate | casual_talk)."""
    try:
        return rag_runner.run(req.question.strip())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
