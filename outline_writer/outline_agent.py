"""
outline_agent.py — Human-in-the-Loop 협업형 목차 작성 LangGraph 멀티에이전트
- 5개 노드: supervisor, web_search_agent, vector_search_agent, content_strategist, communicator
- 엣지:
  START -> supervisor -> route_supervisor(web_search_agent | vector_search_agent | content_strategist | communicator)
  web_search_agent -> vector_search_agent -> communicator -> END
  content_strategist -> communicator -> END
- 상태 유지: MemorySaver + thread_id
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from models import Task
from tools import add_web_pages_json_to_chroma, retrieve, web_search
from utils import get_outline, save_outline, save_state

MAX_REVISIONS = 5

OUTLINE_GRAPH_MERMAID = """graph TD
    START((START)) --> supervisor{supervisor}
    supervisor -->|web_search_agent| web_search_agent[web_search_agent]
    supervisor -->|vector_search_agent| vector_search_agent[vector_search_agent]
    supervisor -->|content_strategist| content_strategist[content_strategist]
    supervisor -->|communicator| communicator[communicator]
    web_search_agent --> vector_search_agent
    vector_search_agent --> communicator
    content_strategist --> communicator
    communicator --> END((END))"""


class OutlineState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    tasks: List[Task]
    topic: str
    outline: str
    is_approved: bool
    revision_count: int
    current_path: str
    next_agent: str
    search_summary: str


class SupervisorDecision(BaseModel):
    next_agent: Literal[
        "web_search_agent",
        "vector_search_agent",
        "content_strategist",
        "communicator",
    ] = Field(..., description="다음으로 실행할 에이전트 이름")
    reason: str = Field(..., description="해당 에이전트를 선택한 이유")


def _get_api_key() -> str:
    return (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()


def _build_llm(temperature: float = 0.3) -> ChatGoogleGenerativeAI:
    api_key = _get_api_key()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=temperature)


def _last_user_text(messages: List[AnyMessage]) -> str:
    for msg in reversed(messages or []):
        if isinstance(msg, HumanMessage):
            return str(msg.content).strip()
    return ""


def _is_approval_text(text: str) -> bool:
    t = (text or "").lower().strip()
    keywords = ["승인", "확정", "좋아요", "완벽", "저장", "approve", "ok", "확정해"]
    return any(k in t for k in keywords) and len(t) <= 60


# =============================================================================
# 5개 핵심 노드 구현
# =============================================================================
def supervisor(state: OutlineState) -> Dict[str, Any]:
    """사용자 요청, 대화 이력, tasks 상태를 분석해 다음 에이전트를 결정한다."""
    user_msg = _last_user_text(state.get("messages", []))
    outline = state.get("outline", "")
    tasks = list(state.get("tasks", []))
    revision_count = int(state.get("revision_count", 0))

    # 1) 이미 초안이 있고 사용자가 최종 승인한 경우 -> communicator에서 최종 확정/저장
    if outline and _is_approval_text(user_msg):
        return {
            "next_agent": "communicator",
            "is_approved": True,
        }

    # 2) 무한 수정 루프 방지
    if revision_count >= MAX_REVISIONS:
        return {
            "next_agent": "communicator",
            "is_approved": True,
        }

    # 3) 최초 시작(목차 없음 & 검색 이력 없음) -> 웹 검색 후 벡터 DB 반영
    if not outline and not state.get("search_summary"):
        next_agent = "web_search_agent"
    elif not outline and state.get("search_summary"):
        next_agent = "content_strategist"
    elif any(k in user_msg for k in ["검색", "트렌드", "최신", "자료 조사", "웹"]):
        next_agent = "web_search_agent"
    elif any(k in user_msg for k in ["문서", "레퍼런스", "벡터", "참고자료"]):
        next_agent = "vector_search_agent"
    else:
        # LLM 기반 동적 라우팅 (API 키 존재 시)
        api_key = _get_api_key()
        next_agent = "content_strategist"
        if api_key and user_msg:
            try:
                llm = _build_llm(temperature=0.0).with_structured_output(SupervisorDecision)
                decision: SupervisorDecision = llm.invoke(
                    f"현재 주제: {state.get('topic', '')}\n"
                    f"목차 존재 여부: {bool(outline)}\n"
                    f"사용자 최근 메시지: {user_msg}\n"
                    "다음 에이전트를 선택하라: web_search_agent(최신 웹 조사), vector_search_agent(ChromaDB 내부 검색), "
                    "content_strategist(목차 작성/수정), communicator(질문 또는 최종 확정 안내)."
                )
                next_agent = decision.next_agent
            except Exception:
                next_agent = "content_strategist"

    return {
        "next_agent": next_agent,
        "tasks": tasks,
    }


def route_supervisor(
    state: OutlineState,
) -> Literal["web_search_agent", "vector_search_agent", "content_strategist", "communicator"]:
    target = state.get("next_agent", "communicator")
    if target in ("web_search_agent", "vector_search_agent", "content_strategist", "communicator"):
        return target
    return "communicator"


def web_search_agent(state: OutlineState) -> Dict[str, Any]:
    """웹 검색 수행 -> JSON 저장 -> Chroma DB 적재 -> 요약 메시지 추가."""
    topic = state.get("topic") or _last_user_text(state.get("messages", []))
    current_path = state.get("current_path") or "./outputs"
    json_path = str(Path(current_path) / "web_results.json")

    results = web_search(query=topic, output_json_path=json_path)
    add_web_pages_json_to_chroma(json_path=json_path, persist_dir="./chroma_db")

    summary_lines = [f"- [{r.get('source', 'Web')}] {r.get('title', '')}" for r in results[:5]]
    summary = "\n".join(summary_lines) or f"- '{topic}' 관련 최신 웹 검색 완료"

    tasks = list(state.get("tasks", []))
    tasks.append(
        Task(
            agent="web_search_agent",
            description=f"'{topic}' 최신 자료 {len(results)}건 웹 검색 및 Chroma DB 적재 완료",
        ).mark_done()
    )

    return {
        "tasks": tasks,
        "search_summary": summary,
        "messages": [AIMessage(content=f"[web_search_agent] 최신 자료 {len(results)}건 수집 및 Chroma DB 적재 완료:\n{summary}")],
    }


def vector_search_agent(state: OutlineState) -> Dict[str, Any]:
    """Chroma DB 리트리버(k=5)에서 관련 문서를 조회하고, 목차가 아직 없으면 초안 생성용 요약을 준비."""
    topic = state.get("topic") or _last_user_text(state.get("messages", []))
    docs = retrieve(query=topic, persist_dir="./chroma_db", k=5)
    snippets = [f"[{i+1}] {d.page_content[:260]}" for i, d in enumerate(docs)]
    vec_summary = "\n".join(snippets) if snippets else "Chroma DB 내 추가 문서 없음"

    tasks = list(state.get("tasks", []))
    tasks.append(
        Task(
            agent="vector_search_agent",
            description=f"Chroma DB 리트리버(k=5)에서 관련 문서 {len(docs)}건 조회 완료",
        ).mark_done()
    )

    # 최초 목차가 아직 없다면 바로 초안 목차도 함께 기획해 첫 턴 UX를 매끄럽게 제공
    outline = state.get("outline", "")
    revision_count = int(state.get("revision_count", 0))
    if not outline:
        draft_res = _draft_or_revise_outline(topic, vec_summary, "", "최초 초안 목차 작성")
        outline = draft_res
        save_outline(state.get("current_path") or "./outputs", outline)
        revision_count += 1
        tasks.append(
            Task(
                agent="content_strategist",
                description=f"검색 자료 기반 1차 초안 목차 생성 및 outline.md 저장 (v{revision_count})",
            ).mark_done()
        )

    return {
        "tasks": tasks,
        "outline": outline,
        "revision_count": revision_count,
        "search_summary": vec_summary,
        "messages": [AIMessage(content=f"[vector_search_agent] Chroma DB 관련 자료 {len(docs)}건 조회 완료.")],
    }


def _draft_or_revise_outline(topic: str, reference_text: str, existing_outline: str, feedback: str) -> str:
    api_key = _get_api_key()
    if api_key:
        try:
            llm = _build_llm(temperature=0.35)
            prompt = (
                "너는 전문 출판·기술 콘텐츠 전략가(content_strategist)이다.\n"
                f"주제: {topic}\n\n"
                f"[참고 검색 자료]\n{reference_text[:2500]}\n\n"
                f"[기존 목차]\n{existing_outline or '(없음 — 신규 초안 작성)'}\n\n"
                f"[사용자 피드백/요청]\n{feedback}\n\n"
                "위 내용을 종합하여 체계적인 마크다운 목차를 작성하라.\n"
                "형식: `# [제목]` 아래 4~5개의 `## Chapter N. [장 제목]`, 각 장마다 2~3개의 `### N.M [절 제목]`과 `- 핵심 요약: ...`을 한국어로 작성하라."
            )
            res = llm.invoke(prompt)
            text = str(res.content).strip()
            if text:
                return text
        except Exception:
            pass

    return (
        f"# {topic} — 심층 기획 목차\n\n"
        f"## Chapter 1. {topic}의 배경과 최신 트렌드\n"
        f"### 1.1 왜 지금 {topic}인가\n- 핵심 요약: 최근 이슈와 시장·사회적 변화 정리\n"
        f"### 1.2 국내외 주요 동향 및 사례\n- 핵심 요약: 수집된 웹/벡터 자료 기반 핵심 사례 비교\n\n"
        f"## Chapter 2. 핵심 원리와 아키텍처 구조\n"
        f"### 2.1 핵심 개념 및 구성 요소\n- 핵심 요약: 실무 관점의 구조와 동작 원리 해설\n"
        f"### 2.2 주요 기술 선택 기준\n- 핵심 요약: 장단점 비교 및 도입 체크리스트\n\n"
        f"## Chapter 3. 실전 적용과 문제 해결 사례\n"
        f"### 3.1 단계별 구축 시나리오\n- 핵심 요약: 현장 적용 프로세스 및 트러블슈팅\n"
        f"### 3.2 성과 지표 및 검증 방법\n- 핵심 요약: 정량적 효과 측정 기준\n\n"
        f"## Chapter 4. 한계점과 향후 전망\n"
        f"### 4.1 리스크 및 개선 과제\n- 핵심 요약: 보안·비용·확장성 측면의 비판적 검토\n"
        f"### 4.2 향후 발전 방향 제언\n- 핵심 요약: 중장기 로드맵 ({feedback[:40]})"
    )


def content_strategist(state: OutlineState) -> Dict[str, Any]:
    """요구사항·검색 결과·기존 목차·사용자 피드백을 종합해 목차를 생성/수정하고 outline.md에 저장한다."""
    current_path = state.get("current_path") or "./outputs"
    topic = state.get("topic") or "기획 주제"
    existing = state.get("outline") or get_outline(current_path)
    feedback = _last_user_text(state.get("messages", [])) or "체계적인 목차 작성"
    reference = state.get("search_summary", "")

    new_outline = _draft_or_revise_outline(topic, reference, existing, feedback)
    saved_path = save_outline(current_path, new_outline)
    revision_count = int(state.get("revision_count", 0)) + 1

    tasks = list(state.get("tasks", []))
    tasks.append(
        Task(
            agent="content_strategist",
            description=f"목차 생성/수정 v{revision_count} 완료 ({saved_path})",
        ).mark_done()
    )

    return {
        "outline": new_outline,
        "revision_count": revision_count,
        "tasks": tasks,
        "messages": [AIMessage(content=f"[content_strategist] 목차 v{revision_count}을(를) 작성하여 저장했습니다.")],
    }


def communicator(state: OutlineState) -> Dict[str, Any]:
    """사용자에게 목차를 제시하고 피드백/최종 승인을 안내하며, 승인 시 최종 파일과 상태를 저장한다."""
    current_path = state.get("current_path") or "./outputs"
    outline = state.get("outline") or get_outline(current_path)
    is_approved = bool(state.get("is_approved", False))
    tasks = list(state.get("tasks", []))

    if is_approved:
        outline_file = save_outline(current_path, outline)
        tasks.append(
            Task(
                agent="communicator",
                description=f"사용자 최종 승인 완료 — {outline_file} 및 state.json 영구 저장",
            ).mark_done()
        )
        final_state = dict(state)
        final_state["tasks"] = tasks
        state_file = save_state(final_state, str(Path(current_path) / "state.json"))
        msg = (
            f"최종 목차가 확정되어 저장되었습니다!\n"
            f"- 목차 파일: {outline_file}\n"
            f"- 상태 파일: {state_file}\n\n"
            f"{outline}"
        )
    else:
        tasks.append(
            Task(
                agent="communicator",
                description=f"목차 초안/수정본(v{state.get('revision_count', 1)}) 제시 및 사용자 피드백 대기",
            ).mark_done()
        )
        msg = (
            f"아래 목차(v{state.get('revision_count', 1)})를 검토해 주세요.\n"
            f"수정이 필요하면 피드백을 입력해 주시고, 이대로 확정하시려면 '승인' 또는 '최종 확정'을 눌러주세요.\n\n"
            f"{outline}"
        )

    return {
        "tasks": tasks,
        "messages": [AIMessage(content=msg)],
    }


def build_outline_graph():
    """MemorySaver 체크포인터가 결합된 협업형 목차 작성 LangGraph를 컴파일해 반환한다."""
    builder = StateGraph(OutlineState)
    builder.add_node("supervisor", supervisor)
    builder.add_node("web_search_agent", web_search_agent)
    builder.add_node("vector_search_agent", vector_search_agent)
    builder.add_node("content_strategist", content_strategist)
    builder.add_node("communicator", communicator)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "web_search_agent": "web_search_agent",
            "vector_search_agent": "vector_search_agent",
            "content_strategist": "content_strategist",
            "communicator": "communicator",
        },
    )
    builder.add_edge("web_search_agent", "vector_search_agent")
    builder.add_edge("vector_search_agent", "communicator")
    builder.add_edge("content_strategist", "communicator")
    builder.add_edge("communicator", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


def run_cli() -> None:
    """터미널에서 Human-in-the-Loop 다회차 목차 협업을 테스트하는 CLI 실행 루프."""
    if not _get_api_key():
        print("⚠️ 경고: GOOGLE_API_KEY가 설정되지 않아 기본 템플릿 모드로 동작합니다.")
    graph = build_outline_graph()
    thread_id = "cli_session_1"
    config = {"configurable": {"thread_id": thread_id}}

    topic = input("목차를 작성할 주제를 입력하세요: ").strip()
    state_input = {
        "messages": [HumanMessage(content=topic)],
        "tasks": [],
        "topic": topic,
        "outline": "",
        "is_approved": False,
        "revision_count": 0,
        "current_path": "./outputs",
        "next_agent": "",
        "search_summary": "",
    }
    res = graph.invoke(state_input, config=config)
    print("\n" + str(res["messages"][-1].content))

    while not res.get("is_approved"):
        fb = input("\n피드백(또는 '승인' 입력 / 종료는 q): ").strip()
        if fb.lower() == "q":
            break
        res = graph.invoke({"messages": [HumanMessage(content=fb)]}, config=config)
        print("\n" + str(res["messages"][-1].content))


if __name__ == "__main__":
    run_cli()
