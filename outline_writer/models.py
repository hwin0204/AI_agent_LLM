"""
models.py — 7-노드 협업형 목차 작성 LangGraph Pydantic 모델 (Task, BusinessAnalysisResult)
"""

from __future__ import annotations

from typing import Any, Dict, Literal

from pydantic import BaseModel, Field


class Task(BaseModel):
    agent: Literal[
        "content_strategist",
        "communicator",
        "web_search_agent",
        "vector_search_agent",
    ] = Field(
        ...,
        description=(
            "작업을 수행할 에이전트 선택: "
            "vector_search_agent(ChromaDB 벡터 저장소 우선 검색), "
            "web_search_agent(벡터 DB 자료 부족 시 웹 보완 검색), "
            "content_strategist(목차 초안 작성 및 피드백 반영 수정), "
            "communicator(사용자 보고·중간 제안·최종 승인 및 저장)"
        ),
    )
    done: bool = Field(default=False, description="작업 완료 여부")
    description: str = Field(..., description="수행할 작업에 대한 구체적 지시 설명")
    done_at: str = Field(default="", description="작업 완료 날짜와 시간 문자열 (YYYY-MM-DD HH:MM:SS)")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent": self.agent,
            "done": self.done,
            "description": self.description,
            "done_at": self.done_at,
        }


class BusinessAnalysisResult(BaseModel):
    user_request: str = Field(
        ...,
        description="'- 목표: OOOO \\n 방법: OOOO' 형식으로 구체화된 현 시점의 사용자 요구사항",
    )
    ai_recommendation: str = Field(
        ...,
        description="AI 팀이 판단한 최적의 다음 단계 방향 및 사용자에게 제시할 추천안",
    )


if __name__ == "__main__":
    t = Task(agent="vector_search_agent", description="테스트 검색")
    print(t.to_dict())
