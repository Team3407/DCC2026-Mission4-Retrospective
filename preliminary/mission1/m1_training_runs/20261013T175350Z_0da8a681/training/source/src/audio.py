from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from src.loaders import DecodedAudio


EXPECTED_SAMPLE_RATE = 8_000


def decode_wav(path: Path) -> DecodedAudio:
    """Decode one uncompressed mono PCM WAV as float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        compression = handle.getcomptype()
        raw = handle.readframes(handle.getnframes())
    if compression != "NONE":
        raise ValueError(f"compressed WAV is unsupported: {path}")
    if channels != 1 or sample_width != 2 or sample_rate != EXPECTED_SAMPLE_RATE:
        raise ValueError(
            f"expected 8 kHz mono 16-bit PCM, got sr={sample_rate}, "
            f"channels={channels}, width={sample_width}: {path}"
        )
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0:
        raise ValueError(f"empty WAV: {path}")
    return DecodedAudio(samples=samples, sample_rate=sample_rate)

