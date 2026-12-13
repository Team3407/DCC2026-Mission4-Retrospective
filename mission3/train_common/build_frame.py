"""Build the train-only call frame used by the Qwen trainer.

Rows are the sorted ``{data}/train/label/*.json`` files and every row is fold ``fit``.
``text`` is ``preprocess.raw_text`` (utterance texts in file order joined by spaces), the
same input the ensemble reads at inference. Row order matters for seeded shuffling.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # m3_inference/
sys.path.insert(0, str(ROOT))

from preprocess import raw_text  # noqa: E402

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]


def find_label_dir(data: Path, split: str) -> Path:
    """split의 label, json, split 디렉터리 순서로 JSON이 있는 위치를 반환한다.

    어느 후보에도 JSON이 없으면 FileNotFoundError를 발생시킨다.
    """
    for candidate in (data / split / "label", data / split / "json", data / split):
        if candidate.is_dir() and any(candidate.glob("*.json")):
            return candidate
    raise FileNotFoundError(f"no {split} label JSON under {data}")


def make_record(path: Path) -> dict:
    """UTF-8 주석 JSON에서 통화 ID, 증상, 전처리 텍스트 레코드를 만든다.

    증상은 허용된 9개 항목으로 제한하고 파이프(|)로 결합한다.
    """
    annotation = json.loads(path.read_text(encoding="utf-8"))
    return {"call_id": path.stem,
            "symptoms": "|".join(sorted(set(annotation.get("symptom") or []) & set(SYMPTOMS))),
            "text": raw_text(annotation)}


def build_fit_frame(data: Path, output: Path) -> Path:
    """정렬한 train 라벨 JSON으로 fit 프레임을 만들어 Parquet으로 저장한다.

    출력 폴더를 생성하고 저장한 경로를 반환한다.
    """
    paths = sorted(find_label_dir(data, "train").glob("*.json"))
    frame = pd.DataFrame([make_record(path) for path in paths])
    frame["fold"] = "fit"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    print(f"train frame: {len(frame)} calls -> {output}", flush=True)
    return output
