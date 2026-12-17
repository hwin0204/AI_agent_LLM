"""
utils.py — {current_path}/data/state.json 및 {current_path}/data/outline.md 저장/조회 유틸리티
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from models import Task


def save_state(current_path: str, state: Dict[str, Any]) -> str:
    """{current_path}/data/state.json에 현재 그래프 상태를 직렬화하여 UTF-8로 저장한다."""
    data_dir = Path(current_path or ".") / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    state_file = data_dir / "state.json"

    serialized_messages: List[List[str]] = []
    for m in state.get("messages", []) or []:
        if isinstance(m, (list, tuple)) and len(m) >= 2:
            serialized_messages.append([str(m[0]), str(m[1])])
        elif hasattr(m, "content"):
            serialized_messages.append([m.__class__.__name__, str(m.content)])
        else:
            serialized_messages.append(["str", str(m)])

    serialized_tasks = [
        t.to_dict() if isinstance(t, Task) else dict(t)
        for t in (state.get("task_history", []) or [])
    ]

    refs = state.get("references", {}) or {}
    docs_meta = []
    for d in refs.get("docs", []) or []:
        if hasattr(d, "metadata"):
            docs_meta.append(dict(d.metadata))
        elif isinstance(d, dict):
            docs_meta.append(dict(d.get("metadata", d)))

    payload = {
        "messages": serialized_messages,
        "task_history": serialized_tasks,
        "references": {
            "queries": list(refs.get("queries", []) or []),
            "docs": docs_meta,
        },
        "user_request": state.get("user_request", ""),
        "ai_recommendation": state.get("ai_recommendation", ""),
        "review_feedback": state.get("review_feedback", ""),
        "supervisor_call_count": int(state.get("supervisor_call_count", 0)),
        "is_approved": bool(state.get("is_approved", False)),
    }

    state_file.write_text(json.dumps(payload, ensure_ascii=False, indent=4), encoding="utf-8")
    return str(state_file)


def get_outline(current_path: str) -> str:
    """{current_path}/data/outline.md 내용을 반환 (없으면 기본 안내 문구)."""
    outline_file = Path(current_path or ".") / "data" / "outline.md"
    if not outline_file.exists():
        return "아직 작성된 목차가 없습니다."
    text = outline_file.read_text(encoding="utf-8").strip()
    return text if text else "아직 작성된 목차가 없습니다."


def save_outline(current_path: str, outline: str) -> str:
    """{current_path}/data/outline.md에 목차 문자열을 저장하고 outline 문자열을 반환한다."""
    data_dir = Path(current_path or ".") / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    outline_file = data_dir / "outline.md"
    outline_file.write_text(outline or "", encoding="utf-8")
    return outline or ""


if __name__ == "__main__":
    print(get_outline("."))
