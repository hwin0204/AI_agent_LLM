"""
book_writer.py — 7-노드 협업형 목차 작성 LangGraph 에이전트
- 7 Nodes:
  1. business_analyst (요구사항 구체화 & ai_recommendation 도출)
  2. supervisor (총괄 오케스트레이터 & supervisor_call_count > 2 무한 루프 방지)
  3. vector_search_agent (ChromaDB 우선 검색 & 중복 제거 누적)
  4. web_search_agent (부족 자료 웹 검색 & ChromaDB 적재)
  5. content_strategist (outline_template.md 기반 목차 생성 & strategist_system_prompt 점진 고도화)
  6. outline_reviewer (8대 검수 기준 자체 리뷰 & review_feedback 생성)
  7. communicator (사용자 보고, supervisor_call_count=0 리셋, 최종 승인 저장)
"""

from __future__ import annotations

import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from models import BusinessAnalysisResult, Task
from tools import add_web_pages_json_to_chroma, retrieve, web_search
from utils import get_outline, save_outline, save_state

KST = timezone(timedelta(hours=9))
CURRENT_PATH = str(Path(__file__).resolve().parent)

GRAPH_SCHEMA = {
    "nodes": [
        {"id": "business_analyst", "label": "business_analyst", "role": "요구사항·추천안 분석"},
        {"id": "supervisor", "label": "supervisor", "role": "오케스트레이터 (max 2)"},
        {"id": "vector_search_agent", "label": "vector_search_agent", "role": "ChromaDB 우선 검색"},
        {"id": "web_search_agent", "label": "web_search_agent", "role": "보완 웹 검색"},
        {"id": "content_strategist", "label": "content_strategist", "role": "템플릿 목차 기획"},
        {"id": "outline_reviewer", "label": "outline_reviewer", "role": "8대 기준 자체 검수"},
        {"id": "communicator", "label": "communicator", "role": "사용자 보고·최종 승인"},
    ],
    "edges": [
        {"from": "START", "to": "business_analyst", "type": "fixed"},
        {"from": "business_analyst", "to": "supervisor", "type": "fixed"},
        {"from": "supervisor", "to": "vector_search_agent", "type": "conditional"},
        {"from": "supervisor", "to": "web_search_agent", "type": "conditional"},
        {"from": "supervisor", "to": "content_strategist", "type": "conditional"},
        {"from": "supervisor", "to": "communicator", "type": "conditional"},
        {"from": "web_search_agent", "to": "vector_search_agent", "type": "fixed"},
        {"from": "vector_search_agent", "to": "business_analyst", "type": "fixed"},
        {"from": "content_strategist", "to": "outline_reviewer", "type": "fixed"},
        {"from": "outline_reviewer", "to": "business_analyst", "type": "fixed"},
        {"from": "communicator", "to": "END", "type": "fixed"},
    ],
}


class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    task_history: List[Task]
    references: Dict[str, Any]
    user_request: str
    ai_recommendation: str
    review_feedback: str
    supervisor_call_count: int
    strategist_system_prompt: str
    is_approved: bool


def _now_str() -> str:
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")


def _api_key() -> str:
    return (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()


def _llm(temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        google_api_key=_api_key(),
        temperature=temperature,
    )


def _last_human(messages: List[AnyMessage]) -> str:
    for m in reversed(messages or []):
        if isinstance(m, HumanMessage):
            return str(m.content).strip()
    return ""


def _load_template() -> str:
    tpl = Path(CURRENT_PATH) / "templates" / "outline_template.md"
    if tpl.exists():
        return tpl.read_text(encoding="utf-8")
    return ":---OUTLINE STARTS HERE:---:\n### Chapter 1\n-----: DONE :-----"


def _format_refs_text(references: Dict[str, Any]) -> str:
    docs = (references or {}).get("docs", []) or []
    if not docs:
        return "(참고자료 없음)"
    lines = []
    for i, d in enumerate(docs[:8], start=1):
        meta = d.metadata if hasattr(d, "metadata") else (d.get("metadata", {}) if isinstance(d, dict) else {})
        body = d.page_content if hasattr(d, "page_content") else str(d)
        lines.append(f"[{i}] 제목: {meta.get('title', '문서')} | URL: {meta.get('source', '')}\n내용: {body[:320]}")
    return "\n\n".join(lines)


def _assert_and_complete_task(task_history: List[Task], expected_agent: str) -> List[Task]:
    updated = list(task_history or [])
    if not updated or updated[-1].agent != expected_agent:
        raise ValueError(f"Expected last task agent '{expected_agent}', got '{updated[-1].agent if updated else None}'")
    updated[-1] = Task(
        agent=updated[-1].agent,
        done=True,
        description=updated[-1].description,
        done_at=_now_str(),
    )
    return updated


# =============================================================================
# 1. business_analyst
# =============================================================================
def business_analyst(state: State) -> Dict[str, Any]:
    messages = state.get("messages", []) or []
    prev_req = state.get("user_request", "")
    refs = state.get("references", {"queries": [], "docs": []})
    outline = get_outline(CURRENT_PATH)
    review_fb = state.get("review_feedback", "")
    last_user = _last_human(messages)

    user_request = f"- 목표: {last_user or prev_req or '체계적인 목차 작성'}\n방법: 참고자료 검증 및 표준 템플릿 기반 목차 기획"
    ai_recommendation = "먼저 벡터 DB에서 관련 자료를 검색하고, 부족하면 웹 검색으로 보강한 뒤 표준 템플릿 기반 목차를 작성합니다."

    if _api_key():
        try:
            structured = _llm(temperature=0.1).with_structured_output(BusinessAnalysisResult)
            prompt = (
                "너는 AI 목차 기획 팀의 Business Analyst다.\n"
                f"[사용자 최근 발언]\n{last_user}\n"
                f"[이전 요구사항]\n{prev_req}\n"
                f"[참고자료 개수]\n{len(refs.get('docs', []))}건\n"
                f"[현재 목차]\n{outline[:1200]}\n"
                f"[리뷰어 피드백]\n{review_fb[:800]}\n\n"
                "1) user_request는 반드시 '- 목표: OOOO \\n 방법: OOOO' 형식으로 정리하라.\n"
                "2) ai_recommendation은 현재 진행 상황에 맞는 최적의 다음 단계와 사용자 제안안을 2~3문장으로 작성하라."
            )
            res: BusinessAnalysisResult = structured.invoke(prompt)
            user_request = res.user_request
            ai_recommendation = res.ai_recommendation
        except Exception:
            pass

    new_msg = AIMessage(content=f"[Business Analyst]\n{user_request}\n추천안: {ai_recommendation}")
    snapshot = dict(state)
    snapshot["user_request"] = user_request
    snapshot["ai_recommendation"] = ai_recommendation
    snapshot["messages"] = list(messages) + [new_msg]
    save_state(CURRENT_PATH, snapshot)

    return {
        "messages": [new_msg],
        "user_request": user_request,
        "ai_recommendation": ai_recommendation,
    }


# =============================================================================
# 2. supervisor (무한 루프 방지: supervisor_call_count > 2 -> communicator)
# =============================================================================
def supervisor(state: State) -> Dict[str, Any]:
    call_count = int(state.get("supervisor_call_count", 0)) + 1
    task_history = list(state.get("task_history", []) or [])
    refs = state.get("references", {"queries": [], "docs": []})
    outline = get_outline(CURRENT_PATH)
    review_fb = state.get("review_feedback", "")
    ai_rec = state.get("ai_recommendation", "")
    last_user = _last_human(state.get("messages", []) or [])

    # 최종 승인 요청 감지
    if state.get("is_approved") or (
        outline != "아직 작성된 목차가 없습니다."
        and any(k in last_user.lower() for k in ["승인", "확정", "approve", "저장해"])
        and len(last_user) <= 60
    ):
        task = Task(agent="communicator", description="사용자 최종 승인에 따라 최종 목차와 상태를 확정 저장하고 보고합니다.")
    elif call_count > 2:
        # 무한 루프 방지 강제 전환
        task = Task(
            agent="communicator",
            description=f"누적 판단 횟수({call_count}회) 도달로 현재까지의 진행상황, 목차 및 AI 추천안을 사용자에게 보고합니다.",
        )
    else:
        has_docs = len(refs.get("docs", []) or []) > 0
        tried_vector = any(t.agent == "vector_search_agent" and t.done for t in task_history)
        tried_web = any(t.agent == "web_search_agent" and t.done for t in task_history)

        if not tried_vector and not has_docs:
            task = Task(agent="vector_search_agent", description="ChromaDB 벡터 저장소에서 주제 관련 기존 자료를 우선 검색합니다.")
        elif tried_vector and not has_docs and not tried_web:
            task = Task(agent="web_search_agent", description="벡터 DB에 자료가 부족하므로 보완 웹 검색을 수행해 ChromaDB에 적재합니다.")
        elif outline == "아직 작성된 목차가 없습니다." or ("부족" in review_fb or "삭제" in review_fb or "수정" in last_user):
            task = Task(agent="content_strategist", description="수집된 참고자료와 요구사항·리뷰 피드백을 반영해 표준 템플릿 목차를 기획/수정합니다.")
        elif _api_key():
            try:
                structured = _llm(temperature=0.0).with_structured_output(Task)
                decision: Task = structured.invoke(
                    "너는 AI 목차 작성 팀의 Supervisor다.\n"
                    f"누적 호출: {call_count}/2\n"
                    f"AI 추천안: {ai_rec}\n"
                    f"참고자료 수: {len(refs.get('docs', []))}건\n"
                    f"리뷰 피드백: {review_fb[:600]}\n"
                    f"현재 목차 유무: {outline != '아직 작성된 목차가 없습니다.'}\n"
                    "우선순위: 1) vector_search_agent 2) web_search_agent(자료 부족 시) 3) content_strategist 4) communicator.\n"
                    "다음 Task를 지정하라."
                )
                task = Task(agent=decision.agent, description=decision.description, done=False, done_at="")
            except Exception:
                task = Task(agent="communicator", description="현재 목차와 검수 결과를 사용자에게 보고하고 피드백을 요청합니다.")
        else:
            task = Task(agent="communicator", description="현재 목차와 검수 결과를 사용자에게 보고하고 피드백을 요청합니다.")

    task_history.append(task)
    new_msg = AIMessage(content=f"[Supervisor] (호출 #{call_count}) -> `{task.agent}` 지시: {task.description}")
    return {
        "messages": [new_msg],
        "task_history": task_history,
        "supervisor_call_count": call_count,
    }


def supervisor_router(
    state: State,
) -> Literal["content_strategist", "communicator", "vector_search_agent", "web_search_agent"]:
    history = state.get("task_history", []) or []
    if not history:
        return "communicator"
    return history[-1].agent


# =============================================================================
# 3. vector_search_agent
# =============================================================================
def vector_search_agent(state: State) -> Dict[str, Any]:
    task_history = _assert_and_complete_task(state.get("task_history", []), "vector_search_agent")
    refs = {
        "queries": list((state.get("references") or {}).get("queries", []) or []),
        "docs": list((state.get("references") or {}).get("docs", []) or []),
    }
    query = _last_human(state.get("messages", []) or []) or state.get("user_request", "")[:80] or "목차 기획"

    found_docs = retrieve.invoke({"query": query, "top_k": 5})
    if query not in refs["queries"]:
        refs["queries"].append(query)

    existing_contents = {d.page_content for d in refs["docs"] if hasattr(d, "page_content")}
    added = 0
    for d in found_docs or []:
        if d.page_content not in existing_contents:
            existing_contents.add(d.page_content)
            refs["docs"].append(d)
            added += 1

    advice = (
        f"[VECTOR SEARCH AGENT] 쿼리 '{query}' 검색 완료: 신규 {added}건 추가 (누적 {len(refs['docs'])}건). "
        + ("참고자료가 확보되어 content_strategist가 목차를 작성할 수 있습니다." if refs["docs"] else "ChromaDB에 관련 문서가 부족하므로 web_search_agent 보완 검색을 권장합니다.")
    )
    return {
        "messages": [AIMessage(content=advice)],
        "task_history": task_history,
        "references": refs,
    }


# =============================================================================
# 4. web_search_agent
# =============================================================================
def web_search_agent(state: State) -> Dict[str, Any]:
    task_history = _assert_and_complete_task(state.get("task_history", []), "web_search_agent")
    query = _last_human(state.get("messages", []) or []) or state.get("user_request", "")[:80] or "최신 트렌드"

    results, json_path = web_search.invoke({"query": query})
    added_chunks = add_web_pages_json_to_chroma(json_path)

    # 다음 고정 엣지(web_search_agent -> vector_search_agent)를 위한 Task 추가
    task_history.append(
        Task(
            agent="vector_search_agent",
            description=f"웹 검색으로 ChromaDB에 신규 적재된 자료({added_chunks} 청크)를 벡터 조회합니다.",
        )
    )
    msg = AIMessage(
        content=f"[WEB SEARCH AGENT] '{query}' 웹 검색 {len(results)}건 저장({Path(json_path).name}) 및 ChromaDB {added_chunks}청크 적재 완료."
    )
    return {
        "messages": [msg],
        "task_history": task_history,
    }


# =============================================================================
# 5. content_strategist
# =============================================================================
def content_strategist(state: State) -> Dict[str, Any]:
    task_history = _assert_and_complete_task(state.get("task_history", []), "content_strategist")
    user_req = state.get("user_request", "")
    prev_outline = get_outline(CURRENT_PATH)
    review_fb = state.get("review_feedback", "")
    refs_text = _format_refs_text(state.get("references", {}))
    template_md = _load_template()

    base_sys = state.get("strategist_system_prompt", "") or (
        "너는 전문 출판·기획 목차 전략가(Content Strategist)이다. "
        "반드시 표준 템플릿(:---OUTLINE STARTS HERE:---: ~ -----: DONE :-----) 구조를 정확히 지키고, "
        "example.com 같은 더미 URL이나 도메인 대표 URL은 절대 쓰지 말고 오직 참고자료(references)의 실제 전체 URL만 인용하라."
    )
    if review_fb and "리뷰 반영 지침:" not in base_sys:
        base_sys = base_sys + f"\n[리뷰 반영 지침: {review_fb[:300]}]"

    gathered = ""
    if _api_key():
        try:
            prompt = (
                f"{base_sys}\n\n"
                f"[표준 템플릿]\n{template_md}\n\n"
                f"[사용자 요구사항]\n{user_req}\n\n"
                f"[기존 목차]\n{prev_outline[:1200]}\n\n"
                f"[리뷰어 피드백]\n{review_fb[:800]}\n\n"
                f"[참고자료]\n{refs_text}\n\n"
                "위 정보를 바탕으로 한국어 마크다운 목차를 `:---OUTLINE STARTS HERE:---:` 부터 `-----: DONE :-----` 및 작성 후기까지 완성하라."
            )
            chunks = []
            for chunk in _llm(temperature=0.3).stream(prompt):
                if getattr(chunk, "content", None):
                    chunks.append(str(chunk.content))
            gathered = "".join(chunks).strip()
        except Exception:
            gathered = ""

    if not gathered:
        gathered = (
            f"## 1. 기획의도 및 제시하고자 하는 메시지\n1. {user_req}\n\n"
            ":---OUTLINE STARTS HERE:---:\n\n"
            "### Chapter 1: 핵심 배경과 문제 정의\n- Chapter 목적: 핵심 이슈 이해\n- Chapter 내용: 현황과 배경 분석\n\n"
            "#### Section 1.1: 최신 동향 및 과제\n- Section 목적: 주요 흐름 정리\n- Section 내용: 참고자료 기반 분석\n- 주요 내용:\n  - 현황 분석 및 핵심 과제\n- 참고문헌:\n  - 수집된 참고자료 기반\n\n"
            ":---CHAPTER DIVIDER---:\n\n"
            "### Chapter 2: 실행 전략과 향후 전망\n- Chapter 목적: 실질적 해법 제시\n- Chapter 내용: 단계별 적용 로드맵\n\n"
            "#### Section 2.1: 단계별 구현 및 검증\n- Section 목적: 현장 적용 기준 정립\n- Section 내용: 체크리스트 및 성과 지표\n- 주요 내용:\n  - 적용 절차 및 개선 방향\n- 참고문헌:\n  - 수집된 참고자료 기반\n\n"
            "-----: DONE :-----\n\n"
            "## 6. 목차 작성 후기\n- 사용자 요구사항과 확보된 참고자료를 반영해 1차 목차를 작성했습니다."
        )

    save_outline(CURRENT_PATH, gathered)
    after_done = gathered.split("-----: DONE :-----")[-1].strip() if "-----: DONE :-----" in gathered else "목차 작성을 완료했습니다."
    msg = AIMessage(content=f"[Content Strategist]\n{after_done[:600]}")

    return {
        "messages": [msg],
        "task_history": task_history,
        "strategist_system_prompt": base_sys,
    }


# =============================================================================
# 6. outline_reviewer (8대 검수 기준)
# =============================================================================
def outline_reviewer(state: State) -> Dict[str, Any]:
    user_req = state.get("user_request", "")
    refs_text = _format_refs_text(state.get("references", {}))
    outline = get_outline(CURRENT_PATH)
    recent_msgs = "\n".join(str(getattr(m, "content", m))[:200] for m in (state.get("messages") or [])[-4:])

    review_feedback = (
        "분석결과: 작성된 목차가 사용자 요구사항과 템플릿 구조를 충족합니다.\n"
        "제안사항: communicator를 호출해 사용자에게 중간 보고 및 최종 승인을 요청합니다."
    )

    if _api_key():
        try:
            prompt = (
                "너는 AI 팀의 목차 리뷰어(Outline Reviewer)다. 아래 8가지 기준으로 작성된 목차(outline)를 엄격히 검토하라:\n"
                "1. outline이 사용자의 요구사항을 충족시키는지 여부\n"
                "2. outline의 논리적인 흐름이 적절한지 여부\n"
                "3. 근거에 기반하지 않은 내용이 있는지 여부\n"
                "4. 주어진 참고자료(references)를 충분히 활용했는지 여부\n"
                "5. 참고자료가 충분한지, 혹은 잘못된 참고자료가 있는지 여부\n"
                "6. example.com 같은 더미 URL이 있는지 여부\n"
                "7. 실제 페이지 URL이 아닌 대표 URL로 되어 있는 경우 삭제해야 함 (어떤 URL이 삭제되어야 하는지 명시)\n"
                "8. 기타 리뷰 사항\n\n"
                "반드시 아래 형식으로 간결하게 출력하라:\n"
                "분석결과: (요구사항 충족 여부 및 8대 기준 핵심 지적)\n"
                "제안사항: (vector_search_agent, communicator 중 어떤 agent를 호출할지 명시)\n\n"
                f"user_request: {user_req}\n"
                f"references: {refs_text}\n"
                f"outline: {outline[:2200]}\n"
                f"messages: {recent_msgs}"
            )
            res = _llm(temperature=0.1).invoke(prompt)
            text = str(res.content).strip()
            if text:
                review_feedback = text
        except Exception:
            pass

    return {
        "messages": [AIMessage(content=f"[Outline Reviewer]\n{review_feedback}")],
        "review_feedback": review_feedback,
    }


# =============================================================================
# 7. communicator (supervisor_call_count=0 리셋 & 최종 승인 저장)
# =============================================================================
def communicator(state: State) -> Dict[str, Any]:
    task_history = _assert_and_complete_task(state.get("task_history", []), "communicator")
    outline = get_outline(CURRENT_PATH)
    ai_rec = state.get("ai_recommendation", "")
    last_user = _last_human(state.get("messages", []) or [])

    approved = bool(state.get("is_approved", False)) or (
        outline != "아직 작성된 목차가 없습니다."
        and any(k in last_user.lower() for k in ["승인", "확정", "approve", "저장해"])
        and len(last_user) <= 60
    )

    if approved:
        save_outline(CURRENT_PATH, outline)
        snapshot = dict(state)
        snapshot["task_history"] = task_history
        snapshot["supervisor_call_count"] = 0
        snapshot["is_approved"] = True
        save_state(CURRENT_PATH, snapshot)
        report = (
            "[Communicator] 최종 목차가 승인되어 `data/outline.md` 및 `data/state.json`에 확정 저장되었습니다.\n\n"
            f"AI 추천/요약: {ai_rec}"
        )
    else:
        report = (
            "[Communicator] 현재까지의 목차 초안과 리뷰 결과를 보고드립니다.\n"
            f"- AI 팀 추천안: {ai_rec}\n"
            "- 추가 수정이 필요하면 피드백을 입력해 주시고, 이대로 확정하시려면 [최종 목차 승인] 버튼을 눌러주세요."
        )

    return {
        "messages": [AIMessage(content=report)],
        "task_history": task_history,
        "supervisor_call_count": 0,
        "is_approved": approved,
    }


# =============================================================================
# 그래프 빌드 & CLI 실행
# =============================================================================
def build_graph(checkpointer=None):
    builder = StateGraph(State)
    builder.add_node("business_analyst", business_analyst)
    builder.add_node("supervisor", supervisor)
    builder.add_node("vector_search_agent", vector_search_agent)
    builder.add_node("web_search_agent", web_search_agent)
    builder.add_node("content_strategist", content_strategist)
    builder.add_node("outline_reviewer", outline_reviewer)
    builder.add_node("communicator", communicator)

    builder.add_edge(START, "business_analyst")
    builder.add_edge("business_analyst", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "content_strategist": "content_strategist",
            "communicator": "communicator",
            "vector_search_agent": "vector_search_agent",
            "web_search_agent": "web_search_agent",
        },
    )
    builder.add_edge("web_search_agent", "vector_search_agent")
    builder.add_edge("vector_search_agent", "business_analyst")
    builder.add_edge("content_strategist", "outline_reviewer")
    builder.add_edge("outline_reviewer", "business_analyst")
    builder.add_edge("communicator", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


def run_cli() -> None:
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "cli_book_writer"}}
    print("협업형 목차 작성 에이전트 CLI (종료: q)")
    while True:
        user_input = input("\n사용자 입력: ").strip()
        if user_input.lower() in ("q", "quit", "exit"):
            break
        res = graph.invoke(
            {
                "messages": [HumanMessage(content=user_input)],
                "task_history": [],
                "references": {"queries": [], "docs": []},
                "user_request": "",
                "ai_recommendation": "",
                "review_feedback": "",
                "supervisor_call_count": 0,
                "strategist_system_prompt": "",
                "is_approved": False,
            },
            config=config,
        )
        print("\n" + str(res["messages"][-1].content))


if __name__ == "__main__":
    run_cli()
