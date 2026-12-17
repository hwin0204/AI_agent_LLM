"""
models.py — 협업형 목차 작성 멀티에이전트 Task 데이터 모델
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field

KST = timezone(timedelta(hours=9))

AgentName = Literal[
    "content_strategist",
    "communicator",
    "vector_search_agent",
    "web_search_agent",
]


class Task(BaseModel):
    agent: AgentName = Field(..., description="작업을 수행하는 에이전트 종류")
    done: bool = Field(default=False, description="해당 작업의 완료 여부")
    description: str = Field(..., description="작업에 대한 구체적 설명")
    done_at: Optional[str] = Field(default=None, description="작업 완료 시각 (ISO 8601)")

    def mark_done(self) -> "Task":
        self.done = True
        self.done_at = datetime.now(KST).isoformat()
        return self

    def to_dict(self) -> Dict[str, Any]:
        """Task를 JSON 파일에 저장할 때 사용하는 딕셔너리 변환 함수."""
        return {
            "agent": self.agent,
            "done": self.done,
            "description": self.description,
            "done_at": self.done_at,
        }


if __name__ == "__main__":
    sample = Task(agent="content_strategist", description="초안 목차 작성").mark_done()
    print(sample.to_dict())
