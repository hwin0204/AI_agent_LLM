"""
tools.py — 웹 검색(Tavily + RSS 폴백), 웹페이지 로더, 청크 분할, Chroma DB 적재 및 리트리버 도구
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
from pathlib import Path
from typing import Any, Dict, List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class SafeHashEmbeddings(Embeddings):
    """Google 임베딩 API 미가용 시 Chroma DB를 중단 없이 유지하는 경량 해시 임베딩 폴백."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[가-힣a-z0-9]{2,}", (text or "").lower()) or ["empty"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            vec[idx] += 1.0 if (digest[4] & 1) == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def _get_embeddings() -> Embeddings:
    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if api_key:
        for model in ("models/text-embedding-004", "models/gemini-embedding-001"):
            try:
                emb = GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key)
                emb.embed_query("ping")
                return emb
            except Exception:
                continue
    return SafeHashEmbeddings(dim=384)


def load_web_page(url: str) -> str:
    """WebBaseLoader(또는 BeautifulSoup)를 활용해 웹 페이지 본문 텍스트를 읽어 반환한다."""
    if not url:
        return ""
    try:
        from langchain_community.document_loaders import WebBaseLoader  # type: ignore

        loader = WebBaseLoader(web_paths=[url])
        docs = loader.load()
        text = "\n".join(d.page_content for d in docs)
        return re.sub(r"\s+", " ", text).strip()[:4000]
    except Exception:
        try:
            from bs4 import BeautifulSoup  # type: ignore

            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            soup = BeautifulSoup(html, "html.parser")
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            return re.sub(r"\s+", " ", soup.get_text(" ")).strip()[:4000]
        except Exception:
            return ""


def web_search(query: str, output_json_path: str = "./outputs/web_results.json") -> List[Dict[str, Any]]:
    """Tavily(우선) 또는 Google News RSS(폴백)로 웹 검색을 수행하고 누락 본문을 보완해 JSON으로 저장한다."""
    results: List[Dict[str, Any]] = []
    tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip()

    if tavily_key:
        try:
            from langchain_tavily import TavilySearch  # type: ignore

            search_tool = TavilySearch(max_results=5, tavily_api_key=tavily_key)
            raw = search_tool.invoke({"query": query})
            items = raw.get("results", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                content = (item.get("content") or "").strip()
                url = (item.get("url") or "").strip()
                if not content and url:
                    content = load_web_page(url)
                results.append(
                    {
                        "title": (item.get("title") or query).strip(),
                        "url": url,
                        "source": "Tavily",
                        "content": content,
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
                source_el = item.find("source")
                source = source_el.text.strip() if source_el is not None and source_el.text else "Google News"
                desc = re.sub(r"<[^>]+>", " ", item.findtext("description") or "").strip()
                content = desc or title
                results.append(
                    {
                        "title": title,
                        "url": url,
                        "source": source,
                        "content": content,
                    }
                )
        except Exception:
            pass

    out_path = Path(output_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def web_page_to_document(page_data: Dict[str, Any]) -> Document:
    """단일 웹 검색 결과 딕셔너리를 메타데이터 포함 LangChain Document로 변환한다."""
    title = str(page_data.get("title", "")).strip()
    content = str(page_data.get("content", "")).strip() or title
    return Document(
        page_content=f"제목: {title}\n내용: {content}",
        metadata={
            "source": str(page_data.get("url") or page_data.get("source") or "web"),
            "title": title,
            "publisher": str(page_data.get("source", "web")),
        },
    )


def web_page_json_to_documents(json_path: str) -> List[Document]:
    """JSON 파일의 웹 검색 결과 목록을 읽어 Document 리스트로 변환한다."""
    path = Path(json_path)
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []
    return [web_page_to_document(item) for item in raw if isinstance(item, dict)]


def split_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Document]:
    """RecursiveCharacterTextSplitter를 사용해 Document 리스트를 청크 단위로 분할한다."""
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(documents)


def documents_to_chroma(documents: List[Document], persist_dir: str = "./chroma_db") -> Chroma:
    """분할된 Document 리스트를 임베딩해 Chroma DB에 영구 저장한다."""
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    embeddings = _get_embeddings()
    vectorstore = Chroma(
        collection_name="outline_research",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    if documents:
        vectorstore.add_documents(documents)
    return vectorstore


def add_web_pages_json_to_chroma(
    json_path: str = "./outputs/web_results.json",
    persist_dir: str = "./chroma_db",
) -> Chroma:
    """JSON 파일 -> Document 변환 -> 청크 분할 -> Chroma DB 저장."""
    docs = web_page_json_to_documents(json_path)
    chunks = split_documents(docs)
    return documents_to_chroma(chunks, persist_dir=persist_dir)


def retrieve(query: str, persist_dir: str = "./chroma_db", k: int = 5) -> List[Document]:
    """Chroma DB에서 vectorstore.as_retriever(search_kwargs={'k': k})로 관련 문서를 조회한다."""
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    embeddings = _get_embeddings()
    vectorstore = Chroma(
        collection_name="outline_research",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    try:
        return retriever.invoke(query)
    except Exception:
        return []


if __name__ == "__main__":
    print("tools.py loaded cleanly.")
