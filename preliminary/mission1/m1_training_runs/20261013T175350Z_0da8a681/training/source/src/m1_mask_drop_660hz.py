"""Fixed, label-free 660 Hz masking-tone detector for the M1 candidate.

The detector is deliberately audio-only.  It removes only contiguous runs of
frames that satisfy the sealed narrow-band test; it never reads a target,
speaker label, transcript, or annotation.  The caller waveform is compacted
after removal and padded only when the WavLM-SV minimum input floor requires it.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.finetune_m1 import SAMPLE_RATE
from src.ssl_utils import MIN_XVECTOR_SAMPLES


TONE_CENTER_HZ = 660.0
TONE_LOW_HZ = 640.0
TONE_HIGH_HZ = 680.0
TONE_NEIGHBOR_LOW_HZ = 560.0
TONE_NEIGHBOR_HIGH_HZ = 760.0
TONE_Q = 30.0
TONE_NFFT = 1_024
TONE_FRAME_SAMPLES = 512
TONE_HOP_SAMPLES = 80
TONE_SNR_DB = 15.0
TONE_POWER_FRACTION = 0.20
TONE_MIN_CONSECUTIVE_FRAMES = 5


def _frame_flags(values: np.ndarray) -> list[bool]:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size < TONE_FRAME_SAMPLES:
        return []
    frequency = np.fft.rfftfreq(TONE_NFFT, 1.0 / SAMPLE_RATE)
    target = np.flatnonzero((frequency >= TONE_LOW_HZ) & (frequency <= TONE_HIGH_HZ))
    neighbors = np.flatnonzero(
        ((frequency >= TONE_NEIGHBOR_LOW_HZ) & (frequency < 620.0))
        | ((frequency > 700.0) & (frequency <= TONE_NEIGHBOR_HIGH_HZ))
    )
    window = np.hanning(TONE_FRAME_SAMPLES)
    flags: list[bool] = []
    for start in range(0, values.size - TONE_FRAME_SAMPLES + 1, TONE_HOP_SAMPLES):
        frame = values[start : start + TONE_FRAME_SAMPLES] * window
        power = np.abs(np.fft.rfft(frame, n=TONE_NFFT)) ** 2
        peak = float(np.max(power[target]))
        neighbor = float(np.median(power[neighbors]))
        total = float(np.sum(power[1:]))
        snr_db = 10.0 * math.log10((peak + 1e-12) / (neighbor + 1e-12))
        fraction = peak / max(total, 1e-12)
        flags.append(snr_db >= TONE_SNR_DB and fraction >= TONE_POWER_FRACTION)
    return flags


def tone_intervals(values: np.ndarray) -> list[tuple[int, int]]:
    """Return sample intervals to remove using the fixed detector contract."""
    flags = _frame_flags(values)
    intervals: list[tuple[int, int]] = []
    begin: int | None = None
    for index, flag in enumerate(flags + [False]):
        if flag and begin is None:
            begin = index
        if not flag and begin is not None:
            end_index = index
            if end_index - begin >= TONE_MIN_CONSECUTIVE_FRAMES:
                start_sample = begin * TONE_HOP_SAMPLES
                end_sample = min(
                    len(values),
                    (end_index - 1) * TONE_HOP_SAMPLES + TONE_FRAME_SAMPLES,
                )
                intervals.append((start_sample, end_sample))
            begin = None
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def mask_drop_waveform(values: np.ndarray) -> np.ndarray:
    """Remove fixed-tone intervals and preserve a model-safe minimum length."""
    source = np.asarray(values, dtype=np.float32).reshape(-1)
    if source.size == 0:
        return np.zeros(MIN_XVECTOR_SAMPLES, dtype=np.float32)
    intervals = tone_intervals(source)
    if not intervals:
        if source.size < MIN_XVECTOR_SAMPLES:
            return np.pad(source, (0, MIN_XVECTOR_SAMPLES - source.size))
        return source.copy()
    pieces: list[np.ndarray] = []
    cursor = 0
    for start, end in intervals:
        if start > cursor:
            pieces.append(source[cursor:start])
        cursor = max(cursor, end)
    if cursor < source.size:
        pieces.append(source[cursor:])
    compacted = (
        np.concatenate(pieces).astype(np.float32, copy=False)
        if pieces
        else np.zeros(0, dtype=np.float32)
    )
    if compacted.size < MIN_XVECTOR_SAMPLES:
        compacted = np.pad(compacted, (0, MIN_XVECTOR_SAMPLES - compacted.size))
    return np.asarray(compacted, dtype=np.float32)


def tone_summary(values: np.ndarray) -> dict[str, Any]:
    flags = _frame_flags(np.asarray(values, dtype=np.float32))
    positive = int(sum(flags))
    max_run = run = 0
    for flag in flags + [False]:
        run = run + 1 if flag else 0
        max_run = max(max_run, run)
    return {
        "frames": len(flags),
        "positive_frames": positive,
        "frame_fraction": float(positive / len(flags)) if flags else 0.0,
        "max_run": max_run,
        "intervals": len(tone_intervals(values)),
        "removed_samples": int(
            sum(end - start for start, end in tone_intervals(values))
        ),
    }
