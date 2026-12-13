"""Narrow mission loaders.

Each model-facing loader materializes only fields allowed for that mission. Training
targets live in separate functions so labels cannot accidentally enter features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.common import load_json


def _integer(value: object, field: str, path: Path) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer in {path}")
    return value


@dataclass(frozen=True)
class M1Segment:
    start_ms: int
    end_ms: int
    speaker: int


@dataclass(frozen=True)
class TimeSpan:
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class DecodedAudio:
    samples: np.ndarray
    sample_rate: int


def load_m1_feature_segments(path: Path) -> tuple[M1Segment, ...]:
    """Read only M1-permitted utterance start/end/speaker fields."""
    raw = load_json(path)
    utterances = raw.get("utterances")
    if not isinstance(utterances, list):
        raise TypeError(f"utterances must be a list in {path}")
    result: list[M1Segment] = []
    for index, utterance in enumerate(utterances):
        if not isinstance(utterance, dict):
            raise TypeError(f"utterances[{index}] must be an object in {path}")
        start = _integer(utterance.get("startAt"), f"utterances[{index}].startAt", path)
        end = _integer(utterance.get("endAt"), f"utterances[{index}].endAt", path)
        speaker = _integer(utterance.get("speaker"), f"utterances[{index}].speaker", path)
        result.append(M1Segment(start, end, speaker))
    return tuple(result)


def load_m1_training_target(path: Path) -> str:
    """Training-only target loader; never pass its output to preprocessing."""
    value = load_json(path).get("gender")
    if value not in {"M", "F"}:
        raise ValueError(f"gender must be M or F in {path}")
    return value


def load_m2_feature_spans(path: Path) -> tuple[TimeSpan, ...]:
    """Read only M2-permitted start/end fields; speaker never leaves this API."""
    raw = load_json(path)
    utterances = raw.get("utterances")
    if not isinstance(utterances, list):
        raise TypeError(f"utterances must be a list in {path}")
    result: list[TimeSpan] = []
    for index, utterance in enumerate(utterances):
        if not isinstance(utterance, dict):
            raise TypeError(f"utterances[{index}] must be an object in {path}")
        start = _integer(utterance.get("startAt"), f"utterances[{index}].startAt", path)
        end = _integer(utterance.get("endAt"), f"utterances[{index}].endAt", path)
        result.append(TimeSpan(start, end))
    return tuple(result)


def load_m2_training_targets(path: Path) -> tuple[int, ...]:
    """Training-only target array, intentionally separate from M2 feature spans."""
    raw = load_json(path)
    utterances = raw.get("utterances")
    if not isinstance(utterances, list):
        raise TypeError(f"utterances must be a list in {path}")
    result: list[int] = []
    for index, utterance in enumerate(utterances):
        if not isinstance(utterance, dict):
            raise TypeError(f"utterances[{index}] must be an object in {path}")
        speaker = _integer(utterance.get("speaker"), f"utterances[{index}].speaker", path)
        if speaker not in {0, 1}:
            raise ValueError(f"speaker must be 0 or 1 in {path}")
        result.append(speaker)
    return tuple(result)


def load_m3_feature_texts(path: Path) -> tuple[str, ...]:
    """Read only transcript text; no speaker, timing, ID, or metadata is returned."""
    raw = load_json(path)
    utterances = raw.get("utterances")
    if not isinstance(utterances, list):
        raise TypeError(f"utterances must be a list in {path}")
    result: list[str] = []
    for index, utterance in enumerate(utterances):
        if not isinstance(utterance, dict):
            raise TypeError(f"utterances[{index}] must be an object in {path}")
        text = utterance.get("text")
        if not isinstance(text, str):
            raise TypeError(f"utterances[{index}].text must be a string in {path}")
        result.append(text)
    return tuple(result)


def _slice_audio(audio: DecodedAudio, start_ms: int, end_ms: int) -> np.ndarray:
    if audio.sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError(f"invalid interval: start_ms={start_ms}, end_ms={end_ms}")
    start_sample = int(start_ms / 1000.0 * audio.sample_rate)
    end_sample = int(end_ms / 1000.0 * audio.sample_rate)
    if end_sample > audio.samples.shape[0]:
        raise ValueError("interval exceeds decoded audio")
    return audio.samples[start_sample:end_sample]


def preprocess_m1(
    audio: DecodedAudio,
    segments: tuple[M1Segment, ...],
) -> tuple[np.ndarray, ...]:
    """Return caller-only slices using WAV plus permitted timing/speaker fields."""
    return tuple(
        _slice_audio(audio, segment.start_ms, segment.end_ms)
        for segment in segments
        if segment.speaker == 1
    )


def preprocess_m2(audio: DecodedAudio, start_ms: int, end_ms: int) -> np.ndarray:
    """Return one utterance slice; no target/speaker argument can enter features."""
    return _slice_audio(audio, start_ms, end_ms)
