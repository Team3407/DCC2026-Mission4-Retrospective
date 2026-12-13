from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "대학부 데이터"
TRAIN_AUDIO_DIR = DATA_ROOT / "Training" / "1.원천데이터" / "TS_서울_구급"
TRAIN_LABEL_DIR = DATA_ROOT / "Training" / "2.라벨링데이터" / "TL_서울_구급"
VALID_AUDIO_DIR = DATA_ROOT / "Validation" / "1.원천데이터" / "VS_서울_구급"
VALID_LABEL_DIR = DATA_ROOT / "Validation" / "2.라벨링데이터" / "VL_서울_구급"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TARGET_SYMPTOMS = (
    "고열",
    "구토",
    "두통",
    "복통",
    "어지러움",
    "열상",
    "오심",
    "전신쇠약",
    "호흡곤란",
)


def sorted_files(directory: Path, suffix: str) -> list[Path]:
    """Return recursive files in a deterministic, basename-first order."""
    files = list(directory.rglob(f"*{suffix}"))
    return sorted(files, key=lambda path: (path.name, path.as_posix()))


def dataset_fingerprint(call_ids: Sequence[str]) -> str:
    """Hash an already sorted call-ID sequence, including item boundaries."""
    payload = "".join(f"{call_id}\n" for call_id in call_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def describe(values: Iterable[float]) -> dict[str, float | int | None]:
    ordered = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not ordered:
        return {"count": 0, "min": None, "p50": None, "p95": None, "max": None, "mean": None}

    def percentile(q: float) -> float:
        position = (len(ordered) - 1) * q
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return ordered[lower]
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def ensure_output_parent(path: Path) -> None:
    # The submission runner may provide a path whose parent does not yet exist.
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
