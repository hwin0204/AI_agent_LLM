"""
rag_engine.py — 서울시 개발 계획 Agentic RAG 핵심 엔진 (LangGraph + ChromaDB + Google Gemini)
- same-folder-py-import 규칙 준수: main.py에서 import하여 사용하며 단독 실행 코드는 __main__ 가드로 격리
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
from typing import Any, Dict, List, Literal

import chromadb
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from pypdf import PdfReader
from typing_extensions import TypedDict


# =============================================================================
# 1. ChromaDB 경량 임베딩 함수 (한글/영문 토큰 + 문자 바이그램 해시 임베딩 — 외부 모델 다운로드 지연 0초)
# =============================================================================
class KoreanHashEmbeddingFunction:
    """Cloud Run 콜드스타트를 최소화하면서 한글·영문 의미 토큰을 안정적으로 벡터화하는 ChromaDB 임베딩."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def name(self) -> str:
        return "korean_hash_embedding_v1"

    def _embed_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        clean = re.sub(r"\s+", " ", (text or "").lower()).strip()
        tokens = re.findall(r"[가-힣a-z0-9]{2,}", clean)
        # 단어 토큰 + 2글자 한글 바이그램으로 한국어 조사 변화에도 높은 리콜 확보
        features: List[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for i in range(len(tok) - 1):
                    features.append(tok[i : i + 2])
        if not features:
            features = [clean or "empty"]

        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def __call__(self, input: List[str]) -> List[List[float]]:
        return [self._embed_one(doc) for doc in input]


# =============================================================================
# 2. VectorStore (ChromaDB) & 문서 로딩/청크 분할 관리
# =============================================================================
class SeoulPlanVectorStore:
    """PDF 및 텍스트 문서를 청크 단위로 분할해 ChromaDB에 저장하고 리트리버 검색을 수행."""

    def __init__(self) -> None:
        self.client = chromadb.EphemeralClient()
        self.embedding_fn = KoreanHashEmbeddingFunction(dim=384)
        self.collection = self.client.get_or_create_collection(
            name="seoul_plan_rag",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self.documents_meta: List[Dict[str, Any]] = []
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=80,
            separators=["\n\n", "\n", ".", " ", ""],
        )

    def clear(self) -> None:
        self.client.delete_collection("seoul_plan_rag")
        self.collection = self.client.get_or_create_collection(
            name="seoul_plan_rag",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self.documents_meta = []

    def extract_pdf_text(self, pdf_bytes: bytes) -> str:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Page {idx}]\n{txt}")
        return "\n\n".join(pages)

    def ingest_text(self, title: str, raw_text: str, source_type: str = "text") -> Dict[str, Any]:
        cleaned = (raw_text or "").strip()
        if not cleaned:
            raise ValueError("추출된 텍스트 내용이 비어 있습니다.")

        chunks = self.splitter.split_text(cleaned)
        base_id = hashlib.md5(f"{title}:{len(self.documents_meta)}:{cleaned[:64]}".encode("utf-8")).hexdigest()[:10]

        ids = [f"{base_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "title": title,
                "source_type": source_type,
                "chunk_index": i + 1,
                "total_chunks": len(chunks),
            }
            for i in range(len(chunks))
        ]
        self.collection.add(ids=ids, documents=chunks, metadatas=metadatas)

        meta_record = {
            "id": base_id,
            "title": title,
            "source_type": source_type,
            "chunk_count": len(chunks),
            "char_count": len(cleaned),
            "preview_chunks": chunks[:3],
        }
        self.documents_meta.append(meta_record)
        return meta_record

    def retrieve(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        total = self.collection.count()
        if total == 0:
            return []
        n_results = min(k, total)
        res = self.collection.query(query_texts=[query], n_results=n_results)
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        items: List[Dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            similarity = round(max(0.0, 1.0 - float(dist)), 3)
            items.append(
                {
                    "content": doc,
                    "title": (meta or {}).get("title", "문서"),
                    "chunk_index": (meta or {}).get("chunk_index", 1),
                    "similarity": similarity,
                }
            )
        return items

    def stats(self) -> Dict[str, Any]:
        return {
            "document_count": len(self.documents_meta),
            "chunk_count": self.collection.count(),
            "documents": self.documents_meta,
        }


# =============================================================================
# 3. 라우터 & 문서 평가 Pydantic 스키마 (RouteQuery, GradeDocuments)
# =============================================================================
class RouteQuery(BaseModel):
    """사용자 질문을 서울시 계획 RAG 검색(vectorstore)과 일반 대화(casual_talk)로 분기."""

    datasource: Literal["vectorstore", "casual_talk"] = Field(
        ...,
        description="서울시 개발 계획, 도시 계획, 교통, 주거, 환경, 정책, 업로드된 문서 관련 질문이면 'vectorstore', 일상 인사·일반 잡담이면 'casual_talk'",
    )


class GradeDocuments(BaseModel):
    """검색된 문서 청크가 사용자 질문과 관련 있는지 yes/no로 평가."""

    binary_score: Literal["yes", "no"] = Field(
        ...,
        description="문서 청크가 질문에 답하는 데 관련이 있으면 'yes', 없으면 'no'",
    )


# =============================================================================
# 4. LangGraph 상태(GraphState) 정의
# =============================================================================
class GraphState(TypedDict):
    question: str
    route: str
    documents: List[Dict[str, Any]]
    graded_docs: List[Dict[str, Any]]
    generation: str
    trace: List[Dict[str, Any]]


# =============================================================================
# 5. Agentic RAG LangGraph 빌더 (route_question, retrieve, grade_documents, generate, casual_talk)
# =============================================================================
MERMAID_GRAPH = """graph TD
    START((START)) --> route_question{route_question}
    route_question -->|vectorstore| retrieve[retrieve: ChromaDB 검색]
    route_question -->|casual_talk| casual_talk[casual_talk: 일반 응답]
    retrieve --> grade_documents[grade_documents: 관련성 평가]
    grade_documents --> generate[generate: RAG 최종 답변]
    generate --> END((END))
    casual_talk --> END"""


def _get_api_key() -> str:
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def _build_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    api_key = _get_api_key()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
    )


class AgenticRagRunner:
    """StateGraph 기반 Agentic RAG 실행기."""

    def __init__(self, vector_store: SeoulPlanVectorStore) -> None:
        self.vs = vector_store
        self.graph = self._compile_graph()

    def _route_question(self, state: GraphState) -> Literal["retrieve", "casual_talk"]:
        question = state["question"]
        api_key = _get_api_key()

        # 등록된 문서가 있고 Gemini API 키가 있을 때 Structured Output 라우터 실행
        if api_key:
            try:
                llm = _build_llm(temperature=0.0)
                structured_llm_router = llm.with_structured_output(RouteQuery)
                route_prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "너는 사용자 질문을 분석해 라우팅하는 전문가다. "
                            "서울시 도시·개발 계획, 교통, 주거, 정책, 재개발, 한강, 환경 또는 업로드된 문서 내용을 묻는 질문이면 'vectorstore'를 선택하고, "
                            "단순 인사(안녕 등)나 일상 잡담이면 'casual_talk'를 선택하라.",
                        ),
                        ("human", "{question}"),
                    ]
                )
                question_router = route_prompt | structured_llm_router
                res: RouteQuery = question_router.invoke({"question": question})
                return "retrieve" if res.datasource == "vectorstore" else "casual_talk"
            except Exception:
                pass

        # 키워드 안전 폴백 라우터
        casual_words = ["안녕", "고마워", "감사", "반가워", "누구", "뭐해", "잘 지내"]
        q_lower = question.lower().strip()
        if any(w in q_lower for w in casual_words) and len(q_lower) <= 20:
            return "casual_talk"
        return "retrieve"

    def _retrieve(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        docs = self.vs.retrieve(question, k=4)
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "route_question",
                "status": "vectorstore",
                "detail": "서울시 계획·문서 기반 RAG 검색 경로(vectorstore)로 라우팅되었습니다.",
            }
        )
        trace.append(
            {
                "node": "retrieve",
                "status": f"{len(docs)}건 검색",
                "detail": f"ChromaDB 리트리버에서 상위 {len(docs)}개의 청크를 조회했습니다.",
            }
        )
        return {"route": "vectorstore", "documents": docs, "trace": trace}

    def _grade_documents(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        docs = state.get("documents", [])
        api_key = _get_api_key()

        filtered_docs: List[Dict[str, Any]] = []
        graded_report: List[Dict[str, Any]] = []

        retrieval_grader = None
        if api_key and docs:
            try:
                llm = _build_llm(temperature=0.0)
                structured_llm_grader = llm.with_structured_output(GradeDocuments)
                grade_prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "너는 검색된 문서 청크가 사용자 질문에 답하는 데 관련성이 있는지 평가하는 심사관이다. "
                            "문서에 질문과 관련된 키워드나 의미가 포함되어 있으면 'yes', 전혀 무관하면 'no'를 반환하라.",
                        ),
                        ("human", "검색 문서:\n{document}\n\n사용자 질문: {question}"),
                    ]
                )
                retrieval_grader = grade_prompt | structured_llm_grader
            except Exception:
                retrieval_grader = None

        q_tokens = set(re.findall(r"[가-힣a-z0-9]{2,}", question.lower()))

        for doc in docs:
            score = "no"
            if retrieval_grader is not None:
                try:
                    grade_res: GradeDocuments = retrieval_grader.invoke(
                        {"question": question, "document": doc["content"]}
                    )
                    score = grade_res.binary_score
                except Exception:
                    score = "yes" if doc.get("similarity", 0) >= 0.08 else "no"
            else:
                d_tokens = set(re.findall(r"[가-힣a-z0-9]{2,}", doc["content"].lower()))
                overlap = len(q_tokens & d_tokens)
                score = "yes" if (overlap >= 1 or doc.get("similarity", 0) >= 0.1) else "no"

            item = dict(doc)
            item["grade"] = score
            graded_report.append(item)
            if score == "yes":
                filtered_docs.append(item)

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "grade_documents",
                "status": f"{len(filtered_docs)}/{len(docs)} 통과",
                "detail": f"GradeDocuments 평가 결과 {len(docs)}건 중 {len(filtered_docs)}건이 관련 청크(yes)로 채택되었습니다.",
            }
        )
        return {"documents": filtered_docs, "graded_docs": graded_report, "trace": trace}

    def _generate(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        docs = state.get("documents", [])
        api_key = _get_api_key()
        trace = list(state.get("trace", []))

        if not docs:
            answer = (
                "현재 ChromaDB에 질문과 직접 관련된 서울시 계획 문서 청크가 없습니다.\n"
                "상단 [RAG 자료 불러오기 및 생성] 패널에서 서울시 개발 계획 PDF 파일이나 텍스트 자료를 먼저 업로드한 뒤 다시 질문해 주세요."
            )
            trace.append(
                {
                    "node": "generate",
                    "status": "근거 부족 안내",
                    "detail": "관련 청크가 없어 문서 업로드를 안내했습니다.",
                }
            )
            return {"generation": answer, "trace": trace}

        context_text = "\n\n".join(
            f"[출처: {d['title']} / 청크 #{d['chunk_index']}]\n{d['content']}" for d in docs
        )

        generation = ""
        if api_key:
            try:
                llm = _build_llm(temperature=0.2)
                rag_prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "너는 서울시 도시·개발 계획 전문 AI 안내원이다. "
                            "반드시 제공된 [검색된 문서 청크]에 근거하여 정확하고 구조적으로 한국어 답변을 작성하라. "
                            "문서에 없는 내용은 추측하지 말고, 출처(문서명·청크 번호)를 함께 밝혀라.",
                        ),
                        ("human", "[검색된 문서 청크]\n{context}\n\n[사용자 질문]\n{question}"),
                    ]
                )
                rag_chain = rag_prompt | llm | StrOutputParser()
                generation = rag_chain.invoke({"context": context_text, "question": question}).strip()
            except Exception as exc:
                generation = f"[참고 청크 기반 요약]\n\n{context_text}\n\n(참고: Gemini 응답 오류로 추출 근거를 직접 표시합니다: {exc})"
        else:
            generation = f"검색된 서울시 계획 관련 근거 청크({len(docs)}건) 요약입니다:\n\n{context_text}"

        trace.append(
            {
                "node": "generate",
                "status": "답변 완료",
                "detail": f"채택된 {len(docs)}건의 청크를 기반으로 최종 RAG 답변을 생성했습니다.",
            }
        )
        return {"generation": generation, "trace": trace}

    def _casual_talk(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        api_key = _get_api_key()
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "route_question",
                "status": "casual_talk",
                "detail": "일반 대화(casual_talk) 경로로 라우팅되어 불필요한 벡터 검색을 생략했습니다.",
            }
        )

        reply = ""
        if api_key:
            try:
                llm = _build_llm(temperature=0.5)
                prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "너는 서울시 개발 계획 Agentic RAG 어시스턴트다. 일반 인사나 일상 질문에 친절하고 간결하게 한국어로 답하고, "
                            "서울시 계획 문서 업로드 후 질의할 수 있음을 자연스럽게 안내하라.",
                        ),
                        ("human", "{question}"),
                    ]
                )
                chain = prompt | llm | StrOutputParser()
                reply = chain.invoke({"question": question}).strip()
            except Exception:
                pass

        if not reply:
            reply = "안녕하세요! 서울시 개발 계획 Agentic RAG 어시스턴트입니다. 상단 패널에 PDF나 계획 문서를 업로드하시면 LangGraph 기반으로 정확한 답변을 찾아드립니다."

        trace.append(
            {
                "node": "casual_talk",
                "status": "일반 응답 완료",
                "detail": "일반 대화 노드에서 직접 응답을 생성했습니다.",
            }
        )
        return {"route": "casual_talk", "documents": [], "graded_docs": [], "generation": reply, "trace": trace}

    def _compile_graph(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("grade_documents", self._grade_documents)
        workflow.add_node("generate", self._generate)
        workflow.add_node("casual_talk", self._casual_talk)

        workflow.add_conditional_edges(
            START,
            self._route_question,
            {
                "retrieve": "retrieve",
                "casual_talk": "casual_talk",
            },
        )
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_edge("grade_documents", "generate")
        workflow.add_edge("generate", END)
        workflow.add_edge("casual_talk", END)
        return workflow.compile()

    def run(self, question: str) -> Dict[str, Any]:
        result = self.graph.invoke(
            {
                "question": question,
                "route": "",
                "documents": [],
                "graded_docs": [],
                "generation": "",
                "trace": [],
            }
        )
        return {
            "ok": True,
            "question": question,
            "route": result.get("route", ""),
            "answer": result.get("generation", ""),
            "graded_docs": result.get("graded_docs", []),
            "accepted_docs": result.get("documents", []),
            "trace": result.get("trace", []),
            "mermaid": MERMAID_GRAPH,
        }


if __name__ == "__main__":
    # 단독 실행 테스트 가드 (import 시 자동 실행 방지)
    vs = SeoulPlanVectorStore()
    runner = AgenticRagRunner(vs)
    print(MERMAID_GRAPH)
