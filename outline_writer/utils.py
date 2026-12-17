"""
utils.py — 그래프 상태(JSON) 및 마크다운 목차(outline.md) 저장/조회 유틸리티
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from models import Task


def _serialize_item(obj: Any) -> Any:
    if isinstance(obj, Task):
        return obj.to_dict()
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "type") and hasattr(obj, "content"):
        return {"role": getattr(obj, "type", "message"), "content": getattr(obj, "content", "")}
    if isinstance(obj, dict):
        return {k: _serialize_item(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize_item(v) for v in obj]
    return obj


def save_state(state: Dict[str, Any], file_path: str = "./outputs/state.json") -> str:
    """현재 그래프 state를 직렬화 가능한 JSON 파일로 저장한다."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = _serialize_item(state)
    path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def get_outline(current_path: str = "./outputs") -> str:
    """current_path 경로의 outline.md 파일 내용을 읽어 문자열로 반환한다 (없으면 빈 문자열)."""
    path = Path(current_path) / "outline.md"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def save_outline(current_path: str, outline: str) -> str:
    """current_path 디렉터리에 outline.md 파일로 목차 내용을 저장하고 저장 경로를 반환한다."""
    dir_path = Path(current_path or "./outputs")
    dir_path.mkdir(parents=True, exist_ok=True)
    file_path = dir_path / "outline.md"
    file_path.write_text(outline or "", encoding="utf-8")
    return str(file_path)


if __name__ == "__main__":
    p = save_outline("./outputs", "# 테스트 목차\n- 1장 개요")
    print("saved:", p, "len:", len(get_outline("./outputs")))
