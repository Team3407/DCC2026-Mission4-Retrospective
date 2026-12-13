"""Small config/path helpers shared by the Hydra-based M3 commands."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path) -> Path:
    """Hydra의 현재 작업 디렉터리에 의존하지 않고 프로젝트 기준 경로를 반환한다."""

    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def nested(config: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    """dict 또는 OmegaConf DictConfig에서 중첩된 키의 값을 읽는다.

    경로 중 키가 없거나 중간 값이 매핑이 아니면 ``default``를 반환한다.
    """

    value: Any = config
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value[key]
    return value
