"""Read call label JSON files and build the model input text (shared by every ensemble member)."""

from __future__ import annotations

import json
from pathlib import Path


def load_calls(directory: Path) -> list[tuple[str, dict]]:
    """폴더의 JSON을 파일명 순서로 읽어 (파일명, 주석 dict) 목록으로 돌려준다. 출력 CSV의 행 순서도 이 순서다."""
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no label JSON files in {directory}")
    return [(path.name, json.loads(path.read_text(encoding="utf-8"))) for path in paths]


def raw_text(annotation: dict) -> str:
    """모델 입력 텍스트: 발화 text를 파일 순서대로 공백으로 이어 붙인다(화자 태그 없음, [개인정보] 표기는 그대로 둔다)."""
    return " ".join(u["text"] for u in annotation["utterances"])
