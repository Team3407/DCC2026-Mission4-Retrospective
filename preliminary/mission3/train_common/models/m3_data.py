"""Data loading utilities for the Mission 3 train/test protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]


def _parse_symptoms(value: Any) -> set[str]:
    """증상 값을 집합으로 정규화해 반환한다.

    쉼표와 파이프 구분 문자열, 목록·튜플·집합을 처리하고 None과 NaN은 빈 집합으로 바꾼다.
    """
    if isinstance(value, (list, tuple, set)):
        return {str(x) for x in value}
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    return {item.strip() for item in str(value).replace(",", "|").split("|") if item.strip()}


def load_calls(path: str | Path) -> pd.DataFrame:
    """표준 calls.parquet을 읽고 레거시 symptom9 Parquet도 정규화한다.

    표준 형식은 ``fold``와 파이프로 구분된 ``symptoms``를 사용한다.
    레거시 형식의 ``split``과 증상별 이진 열은 train/test만 fit/test로 변환하며 검증 fold는 쓰지 않는다.
    반환 프레임의 ``labels``는 증상 순서에 따른 [통화 수, 9] float32 배열이다.
    """

    frame = pd.read_parquet(path).copy()
    if "text" not in frame.columns:
        raise ValueError(f"{path} must contain a text column")

    if "symptoms" not in frame.columns:
        missing = [name for name in SYMPTOMS if name not in frame.columns]
        if missing:
            raise ValueError(f"{path} is missing symptom columns: {missing}")
        frame["symptoms"] = frame[SYMPTOMS].apply(
            lambda row: "|".join(name for name, value in zip(SYMPTOMS, row) if int(value) == 1),
            axis=1,
        )

    if "fold" not in frame.columns:
        if "split" not in frame.columns:
            raise ValueError(f"{path} must contain fold or split")
        frame["fold"] = frame["split"].map({"train": "fit", "test": "test"})

    frame["text"] = frame["text"].fillna("").astype(str)
    folds = set(frame["fold"].dropna().astype(str).unique())
    if frame["fold"].isna().any() or not folds.issubset({"fit", "test"}):
        raise ValueError(
            f"{path} contains unsupported folds; only train/fit and test are allowed"
        )
    frame["fold"] = frame["fold"].astype(str)
    frame["labels"] = frame["symptoms"].map(
        lambda value: np.asarray([int(name in _parse_symptoms(value)) for name in SYMPTOMS], dtype=np.float32)
    )
    return frame.reset_index(drop=True)


def threshold_pos_weight(path: str | Path) -> np.ndarray:
    """증상별 BCE ``pos_weight``를 임계값 설정 파일에서 계산한다.

    가중치 ``w``에서 기대 손실의 최적점은 보정된 양성 확률 ``1 / (1 + w)``에서 0.5를 넘는다.
    ``w = (1 - t) / t``로 학습하고 0.5에서 자르면 비가중 모델을 ``t``에서 자른 결과와 같다.
    입력은 증상 이름을 키로 하는 ``thresholds.json``이다.
    """

    thresholds = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(thresholds) != set(SYMPTOMS):
        raise ValueError(f"{path} must contain exactly these symptoms: {SYMPTOMS}")
    values = np.asarray([float(thresholds[name]) for name in SYMPTOMS], dtype=np.float64)
    if not np.all((values > 0) & (values < 1)):
        raise ValueError(f"{path} thresholds must lie strictly between 0 and 1")
    return (1 - values) / values


class CallsDataset(Dataset):
    """학습 프레임의 통화 텍스트와 증상 라벨을 Dataset 항목으로 제공한다."""

    def __init__(self, frame: pd.DataFrame) -> None:
        """프레임의 ``text`` 열과 라벨 배열을 Dataset 내부에 보관한다."""
        self.texts = frame["text"].tolist()
        self.labels = np.stack(frame["labels"].to_numpy())

    def __len__(self) -> int:
        """저장된 통화 텍스트의 개수를 반환한다."""
        return len(self.texts)

    def __getitem__(self, index: int) -> tuple[str, np.ndarray]:
        """인덱스에 해당하는 텍스트와 9개 증상 라벨을 반환한다."""
        return self.texts[index], self.labels[index]
