from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def infer_run_directory(checkpoint: str | Path) -> Path:
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if checkpoint_path.name == "best_model":
        return checkpoint_path.parent
    if (
        checkpoint_path.name.startswith("checkpoint-")
        and checkpoint_path.parent.name == "checkpoints"
    ):
        return checkpoint_path.parent.parent
    return checkpoint_path.parent
