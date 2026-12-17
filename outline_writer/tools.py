"""
tools.py — ChromaDB 영구 저장소, GoogleGenerativeAIEmbeddings, @tool web_search / retrieve 도구
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

KST = timezone(timedelta(hours=9))
CURRENT_PATH = str(Path(__file__).resolve().parent)
CHROMA_DIR = str(Path(CURRENT_PATH) / "data" / "chroma_store")


class FallbackHashEmbeddings(Embeddings):
    """Google 임베딩 API 미가용 시 ChromaDB 안정 동작을 보장하는 384차원 폴백 임베딩."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[가-힣a-z0-9]{2,}", (text or "").lower()) or ["empty"]
        for tok in tokens:
            d = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(d[:4], "little") % self.dim
            vec[idx] += 1.0 if (d[4] & 1) == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


_vectorstore_cache: Chroma | None = None
_embedding_dim: int = 768


def get_vectorstore() -> Chroma:
    """전역 ChromaDB 인스턴스를 지연 초기화하여 반환한다."""
    global _vectorstore_cache, _embedding_dim
    if _vectorstore_cache is not None:
        return _vectorstore_cache

    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    emb: Embeddings = FallbackHashEmbeddings(dim=384)
    _embedding_dim = 384

    if api_key:
        for model in ("models/text-embedding-004", "models/gemini-embedding-001"):
            try:
                candidate = GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key)
                probe = candidate.embed_query("ping")
                emb = candidate
                _embedding_dim = len(probe)
                break
            except Exception:
                continue

    _vectorstore_cache = Chroma(
        collection_name="book_writer_chroma",
        embedding_function=emb,
        persist_directory=CHROMA_DIR,
    )
    return _vectorstore_cache


def get_embedding_dim() -> int:
    get_vectorstore()
    return _embedding_dim


def load_web_page(url: str) -> str:
    """WebBaseLoader(verify_ssl=False) 또는 BeautifulSoup으로 웹 페이지 본문을 로드·정제한다."""
    if not url:
        return ""
    try:
        from langchain_community.document_loaders import WebBaseLoader  # type: ignore

        loader = WebBaseLoader(url, verify_ssl=False)
        docs = loader.load()
        raw = "\n".join(d.page_content for d in docs)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        raw = re.sub(r"\t{2,}", " ", raw)
        return raw.strip()[:5000]
    except Exception:
        try:
            from bs4 import BeautifulSoup  # type: ignore

            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            soup = BeautifulSoup(html, "html.parser")
            for t in soup(["script", "style", "nav", "footer"]):
                t.decompose()
            raw = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n"))
            raw = re.sub(r"\t{2,}", " ", raw)
            return raw.strip()[:5000]
        except Exception:
            return ""


@tool
def web_search(query: str) -> Tuple[List[Dict[str, Any]], str]:
    """Tavily(우선) 또는 Google News RSS(폴백)로 웹 검색을 수행하고 JSON 저장 후 (results, json_path) 반환."""
    results: List[Dict[str, Any]] = []
    tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip()

    if tavily_key:
        try:
            from tavily import TavilyClient  # type: ignore

            client = TavilyClient(api_key=tavily_key)
            resp = client.search(query=query, search_depth="advanced", include_raw_content=True, max_results=5)
            for item in resp.get("results", []):
                url = (item.get("url") or "").strip()
                raw_content = item.get("raw_content")
                content = (item.get("content") or "").strip()
                if not raw_content and url:
                    loaded = load_web_page(url)
                    raw_content = loaded or content
                results.append(
                    {
                        "title": (item.get("title") or query).strip(),
                        "url": url,
                        "content": content,
                        "raw_content": raw_content or content,
                    }
                )
        except Exception:
            pass

    if not results:
        try:
            encoded = urllib.parse.quote(query)
            rss_url = f"https://news.google.com/rss/search?q={encoded}&hl=ko&gl=KR&ceid=KR:ko"
            req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            for item in root.findall(".//item")[:5]:
                title = (item.findtext("title") or "").strip()
                url = (item.findtext("link") or "").strip()
                desc = re.sub(r"<[^>]+>", " ", item.findtext("description") or "").strip()
                results.append(
                    {
                        "title": title,
                        "url": url,
                        "content": desc or title,
                        "raw_content": desc or title,
                    }
                )
        except Exception:
            pass

    data_dir = Path(CURRENT_PATH) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(KST).strftime("%Y_%m%d_%H%M%S")
    resources_json_path = str(data_dir / f"resources_{ts}.json")
    Path(resources_json_path).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results, resources_json_path


def web_page_to_document(web_page: Dict[str, Any]) -> Document:
    """raw_content와 content 중 길이가 더 긴 본문을 선택해 Document로 변환한다."""
    raw_c = str(web_page.get("raw_content") or "")
    short_c = str(web_page.get("content") or "")
    body = raw_c if len(raw_c) >= len(short_c) else short_c
    return Document(
        page_content=body.strip() or str(web_page.get("title") or ""),
        metadata={
            "title": str(web_page.get("title") or "웹 문서"),
            "source": str(web_page.get("url") or web_page.get("source") or "manual_input"),
        },
    )


def web_page_json_to_documents(json_file: str) -> List[Document]:
    path = Path(json_file)
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []
    return [web_page_to_document(p) for p in raw if isinstance(p, dict)]


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> List[Document]:
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(documents)


def documents_to_chroma(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> int:
    """기존 ChromaDB에 저장된 source URL을 조회해 신규 URL 문서만 중복 제거 후 분할 적재한다."""
    vs = get_vectorstore()
    existing_sources = set()
    try:
        stored = vs._collection.get(include=["metadatas"])
        for m in stored.get("metadatas") or []:
            if isinstance(m, dict) and m.get("source"):
                existing_sources.add(m["source"])
    except Exception:
        pass

    new_docs = [
        d for d in documents
        if not d.metadata.get("source") or d.metadata.get("source") not in existing_sources
    ]
    if not new_docs:
        return 0
    splits = split_documents(new_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if splits:
        vs.add_documents(splits)
    return len(splits)


def add_web_pages_json_to_chroma(
    json_file: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> int:
    docs = web_page_json_to_documents(json_file)
    return documents_to_chroma(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


@tool
def retrieve(query: str, top_k: int = 5) -> List[Document]:
    """ChromaDB 리트리버(k=top_k)에서 관련 문서를 조회한다."""
    vs = get_vectorstore()
    try:
        if vs._collection.count() == 0:
            return []
        retriever = vs.as_retriever(search_kwargs={"k": top_k})
        return retriever.invoke(query)
    except Exception:
        return []


def get_chroma_chunks_summary(limit: int = 30) -> Dict[str, Any]:
    """프론트엔드 RagKnowledgePanel 표시용 청크·문서·임베딩 차원 요약."""
    vs = get_vectorstore()
    try:
        data = vs._collection.get(include=["documents", "metadatas"])
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
    except Exception:
        docs, metas = [], []

    sources = set()
    chunks = []
    for idx, (doc_text, meta) in enumerate(zip(docs, metas), start=1):
        m = meta if isinstance(meta, dict) else {}
        src = m.get("source", "manual")
        sources.add(src)
        if idx <= limit:
            chunks.append(
                {
                    "index": idx,
                    "title": m.get("title", "문서"),
                    "source": src,
                    "preview": str(doc_text or "")[:220],
                }
            )

    return {
        "document_count": len(sources),
        "chunk_count": len(docs),
        "embedding_dim": get_embedding_dim(),
        "chunks": chunks,
    }


if __name__ == "__main__":
    print("tools.py ready:", CHROMA_DIR)
