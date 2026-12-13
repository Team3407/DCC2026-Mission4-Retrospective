from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset
from transformers import AutoFeatureExtractor


@dataclass(frozen=True, slots=True)
class Utterance:
    audio_file: str
    audio_path: Path
    start_at: int
    end_at: int
    label: int

    @property
    def duration_ms(self) -> int:
        return self.end_at - self.start_at


def discover_utterances(
    data_root: str | Path,
    split: str,
    *,
    strict: bool = True,
    limit: int | None = None,
) -> list[Utterance]:
    """Build an utterance index using only audio path, start/end time, and label."""
    split_root = Path(data_root).expanduser().resolve() / split
    wav_dir = split_root / "wav"
    label_dir = split_root / "label"
    if not wav_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(
            f"Expected '{wav_dir}' and '{label_dir}'. The data tree must contain only "
            "data/train and data/test splits."
        )

    label_paths = sorted(label_dir.glob("*.json"))
    if not label_paths:
        raise FileNotFoundError(f"No JSON labels found in {label_dir}")

    utterances: list[Utterance] = []
    for label_path in label_paths:
        audio_path = wav_dir / f"{label_path.stem}.wav"
        if not audio_path.is_file():
            if strict:
                raise FileNotFoundError(f"Missing WAV for {label_path.name}: {audio_path}")
            continue

        with label_path.open("r", encoding="utf-8") as handle:
            annotation = json.load(handle)

        for item in annotation.get("utterances", []):
            start_at = int(item["startAt"])
            end_at = int(item["endAt"])
            label = int(item["speaker"])
            if end_at <= start_at:
                if strict:
                    raise ValueError(
                        f"Invalid interval in {label_path}: startAt={start_at}, endAt={end_at}"
                    )
                continue
            if label not in (0, 1):
                if strict:
                    raise ValueError(f"Invalid speaker={label} in {label_path}")
                continue

            utterances.append(
                Utterance(
                    audio_file=audio_path.name,
                    audio_path=audio_path,
                    start_at=start_at,
                    end_at=end_at,
                    label=label,
                )
            )
            if limit is not None and len(utterances) >= limit:
                return utterances

    return utterances


def validate_disjoint_calls(
    train_utterances: list[Utterance],
    eval_utterances: list[Utterance],
) -> None:
    """Prevent call-level leakage between the training and evaluation splits."""
    train_calls = {item.audio_file for item in train_utterances}
    eval_calls = {item.audio_file for item in eval_utterances}
    overlap = sorted(train_calls & eval_calls)
    if overlap:
        examples = ", ".join(overlap[:5])
        raise ValueError(
            f"Train/test call overlap detected: {len(overlap)} duplicated WAV files. "
            f"Examples: {examples}. Remove every Test call from data/train before training."
        )


def _crop_or_pad(
    waveform: np.ndarray,
    *,
    sample_rate: int,
    min_duration_seconds: float,
    max_duration_seconds: float,
    crop: Literal["random", "center"],
) -> np.ndarray:
    min_samples = max(1, round(min_duration_seconds * sample_rate))
    max_samples = max(min_samples, round(max_duration_seconds * sample_rate))

    if waveform.size > max_samples:
        max_offset = waveform.size - max_samples
        offset = random.randint(0, max_offset) if crop == "random" else max_offset // 2
        waveform = waveform[offset : offset + max_samples]

    if waveform.size < min_samples:
        missing = min_samples - waveform.size
        left = missing // 2
        right = missing - left
        waveform = np.pad(waveform, (left, right))

    return np.ascontiguousarray(waveform, dtype=np.float32)


class RoleAudioDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        utterances: list[Utterance],
        *,
        target_sample_rate: int = 16_000,
        min_duration_seconds: float = 0.25,
        max_duration_seconds: float = 6.0,
        crop: Literal["random", "center"] = "center",
    ) -> None:
        self.utterances = utterances
        self.target_sample_rate = target_sample_rate
        self.min_duration_seconds = min_duration_seconds
        self.max_duration_seconds = max_duration_seconds
        self.crop = crop

    def __len__(self) -> int:
        return len(self.utterances)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.utterances[index]
        with sf.SoundFile(item.audio_path) as audio:
            source_rate = int(audio.samplerate)
            start_frame = max(0, round(item.start_at * source_rate / 1000))
            end_frame = min(len(audio), round(item.end_at * source_rate / 1000))
            if end_frame <= start_frame:
                raise ValueError(
                    f"Empty interval for {item.audio_path}: {item.start_at}-{item.end_at}"
                )
            audio.seek(start_frame)
            waveform = audio.read(end_frame - start_frame, dtype="float32", always_2d=False)

        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1)
        if source_rate != self.target_sample_rate:
            divisor = math.gcd(source_rate, self.target_sample_rate)
            waveform = resample_poly(
                waveform,
                self.target_sample_rate // divisor,
                source_rate // divisor,
            ).astype(np.float32, copy=False)

        waveform = _crop_or_pad(
            waveform,
            sample_rate=self.target_sample_rate,
            min_duration_seconds=self.min_duration_seconds,
            max_duration_seconds=self.max_duration_seconds,
            crop=self.crop,
        )
        return {"waveform": waveform, "labels": item.label}


class W2VBertDataCollator:
    def __init__(self, feature_extractor: AutoFeatureExtractor, sample_rate: int) -> None:
        self.feature_extractor = feature_extractor
        self.sample_rate = sample_rate

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        waveforms = [feature["waveform"] for feature in features]
        batch = self.feature_extractor(
            waveforms,
            sampling_rate=self.sample_rate,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor(
            [feature["labels"] for feature in features], dtype=torch.long
        )
        return dict(batch)


def load_feature_extractor(model_name_or_path: str) -> AutoFeatureExtractor:
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name_or_path)
    if getattr(feature_extractor, "sampling_rate", 16_000) != 16_000:
        raise ValueError("W2V-BERT feature extractor must use a 16 kHz sampling rate")
    return feature_extractor
