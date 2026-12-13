"""Mission 1 (신고자 성별 분류) 최종 모델 — schema34 3-모델 확률 결합.

구성 (가중치 합 1, 최종 판정 threshold 0.5 고정)
  0.5470 × WavLM-SV  (fine-tune, 4초 조각 logit의 10% 절사 평균)
  0.1118 × WavLM-SV  (660 Hz 개인정보 마스킹 톤 구간을 지운 입력으로 fine-tune, 10% 절사 평균)
  0.3412 × TitaNet-L (fine-tune, 통화당 임베딩 1개 + 선형 head)

입력 규칙
  - 라벨 JSON에서는 utterances[].startAt / endAt / speaker 만 읽는다.
  - speaker == 1(신고자) 구간만 이어 붙여 쓴다. 대원 음성·text·기타 필드는 읽지 않는다.
  - 라벨(gender)을 인자로 받는 전처리 함수는 없다.

배치 크기 8은 성능 옵션이 아니라 학습·공식 채점과 같은 입력을 만들기 위한 계약값이다
(WavLM 입력은 배치 안 최대 길이로 0-패딩되므로 배치 구성이 바뀌면 입력값이 달라진다).
"""
from __future__ import annotations

import json
import math
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 8_000          # 원천 WAV: 8 kHz mono 16-bit PCM
SSL_SAMPLE_RATE = 16_000     # WavLM / TitaNet 입력 표본율
BATCH_SIZE = 8               # 배포 batch 계약
THRESHOLD = 0.5              # 주최측 공지: 확률 >= 0.5 -> 여성(F)
FUSION_WEIGHTS = (0.547, 0.1118, 0.3412)  # (WavLM, 마스킹 제거 WavLM, TitaNet)

CHUNK_SAMPLES = 4 * SAMPLE_RATE     # WavLM 조각 길이 4초
MIN_XVECTOR_SAMPLES = 8_000         # WavLM x-vector TDNN이 요구하는 최소 입력 길이
TRIM_FRACTION = 0.10                # 조각 logit 양쪽 10% 절사
TITANET_MIN_SAMPLES = 4_000         # 16 kHz 기준 0.25초
TITANET_MAX_SAMPLES = 960_000       # 16 kHz 기준 앞 60초만 사용

# 660 Hz 마스킹 톤 검출기 (라벨 없이 오디오만 보고 고정 규칙으로 판정)
TONE_LOW_HZ, TONE_HIGH_HZ = 640.0, 680.0
TONE_NFFT, TONE_FRAME, TONE_HOP = 1_024, 512, 80
TONE_SNR_DB, TONE_POWER_FRACTION, TONE_MIN_FRAMES = 15.0, 0.20, 5


# ───────────────────────── 입력 읽기 ─────────────────────────
@dataclass(frozen=True)
class Segment:
    start_ms: int
    end_ms: int
    speaker: int


def paired_inputs(audio_dir: Path, label_dir: Path) -> list[tuple[Path, Path]]:
    """WAV와 JSON을 파일명(통화 ID)으로 짝지어 이름순으로 반환한다. 하위 폴더도 찾는다."""
    def collect(directory: Path, suffix: str) -> dict[str, Path]:
        files = sorted(directory.rglob(f"*{suffix}"), key=lambda p: (p.name, p.as_posix()))
        files = [p for p in files if not p.name.startswith("._")]  # macOS AppleDouble 제외
        table = {p.stem: p for p in files}
        if len(table) != len(files):
            raise ValueError(f"duplicate file name under {directory}")
        return table

    wavs, labels = collect(audio_dir, ".wav"), collect(label_dir, ".json")
    if set(wavs) != set(labels):
        missing = sorted(set(wavs) ^ set(labels))[:5]
        raise ValueError(f"WAV/JSON names differ, e.g. {missing}")
    return [(wavs[stem], labels[stem]) for stem in sorted(wavs)]


def decode_wav(path: Path) -> np.ndarray:
    """8 kHz mono 16-bit PCM WAV를 [-1, 1] float32로 읽는다."""
    with wave.open(str(path), "rb") as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError(f"expected 8 kHz mono 16-bit PCM: {path}")
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0:
        raise ValueError(f"empty WAV: {path}")
    return samples


def load_segments(path: Path) -> list[Segment]:
    """라벨 JSON에서 허용 필드(startAt, endAt, speaker)만 읽는다."""
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return [Segment(int(u["startAt"]), int(u["endAt"]), int(u["speaker"])) for u in raw["utterances"]]


def caller_spans(samples: np.ndarray, segments: list[Segment]) -> list[np.ndarray]:
    """신고자(speaker == 1) 구간만 라벨 순서대로 잘라 반환한다.

    오디오 길이를 넘는 구간은 끝을 잘라 쓰고, 길이 0인 구간은 건너뛴다
    (배포 Validation에는 이런 구간이 없어 결과에 영향이 없다).
    """
    spans = []
    for s in segments:
        if s.speaker != 1:
            continue
        begin = max(0, int(s.start_ms / 1000 * SAMPLE_RATE))
        end = min(samples.size, int(s.end_ms / 1000 * SAMPLE_RATE))
        if end > begin:
            spans.append(samples[begin:end])
    return spans


# ───────────────────────── 660 Hz 마스킹 톤 제거 ─────────────────────────
def _tone_flags(values: np.ndarray) -> list[bool]:
    """512표본 프레임(10 ms hop)마다 640–680 Hz 협대역 톤 여부를 판정한다."""
    if values.size < TONE_FRAME:
        return []
    freq = np.fft.rfftfreq(TONE_NFFT, 1.0 / SAMPLE_RATE)
    target = np.flatnonzero((freq >= TONE_LOW_HZ) & (freq <= TONE_HIGH_HZ))
    neighbors = np.flatnonzero(((freq >= 560.0) & (freq < 620.0)) | ((freq > 700.0) & (freq <= 760.0)))
    window = np.hanning(TONE_FRAME)
    flags = []
    for start in range(0, values.size - TONE_FRAME + 1, TONE_HOP):
        power = np.abs(np.fft.rfft(values[start:start + TONE_FRAME] * window, n=TONE_NFFT)) ** 2
        peak = float(np.max(power[target]))
        snr_db = 10.0 * math.log10((peak + 1e-12) / (float(np.median(power[neighbors])) + 1e-12))
        flags.append(snr_db >= TONE_SNR_DB and peak / max(float(np.sum(power[1:])), 1e-12) >= TONE_POWER_FRACTION)
    return flags


def remove_masking_tone(values: np.ndarray) -> np.ndarray:
    """5프레임 이상 연속된 톤 구간을 지우고 남은 음성을 이어 붙인다 (최소 길이는 0-패딩)."""
    source = np.asarray(values, dtype=np.float32).reshape(-1)
    if source.size == 0:
        return np.zeros(MIN_XVECTOR_SAMPLES, dtype=np.float32)
    intervals, begin = [], None
    for index, flag in enumerate(_tone_flags(source) + [False]):
        if flag and begin is None:
            begin = index
        if not flag and begin is not None:
            if index - begin >= TONE_MIN_FRAMES:
                intervals.append((begin * TONE_HOP, min(source.size, (index - 1) * TONE_HOP + TONE_FRAME)))
            begin = None
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    if merged:
        pieces, cursor = [], 0
        for start, end in merged:
            if start > cursor:
                pieces.append(source[cursor:start])
            cursor = max(cursor, end)
        if cursor < source.size:
            pieces.append(source[cursor:])
        source = np.concatenate(pieces).astype(np.float32) if pieces else np.zeros(0, np.float32)
    else:
        source = source.copy()
    if source.size < MIN_XVECTOR_SAMPLES:
        source = np.pad(source, (0, MIN_XVECTOR_SAMPLES - source.size))
    return source


# ───────────────────────── WavLM-SV 분기 ─────────────────────────
def split_chunks(values: np.ndarray) -> list[np.ndarray]:
    """4초 조각으로 나누고, 0.5초 미만의 꼬리는 앞 조각에 붙인다."""
    pieces = [values[i:i + CHUNK_SAMPLES] for i in range(0, len(values), CHUNK_SAMPLES)] or [values]
    if len(pieces) > 1 and len(pieces[-1]) < MIN_XVECTOR_SAMPLES // 2:
        tail = pieces.pop()
        pieces[-1] = np.concatenate([pieces[-1], tail])
    return pieces


def upsample_8k_to_16k(values: np.ndarray) -> np.ndarray:
    """앞 4초만 남기고 선형 보간으로 16 kHz로 올린다."""
    signal = np.asarray(values, dtype=np.float32).reshape(-1)[:CHUNK_SAMPLES]
    if signal.size == 0:
        return np.zeros(1, dtype=np.float32)
    positions = np.linspace(0, signal.size - 1, int(signal.size * 2))
    return np.interp(positions, np.arange(signal.size), signal).astype(np.float32)


def trimmed_mean(logits: np.ndarray) -> float:
    """조각 logit을 정렬해 양쪽 floor(0.1·n)개씩 버린 평균 (n < 10이면 단순 평균)."""
    values = np.asarray(logits).reshape(-1)
    trim = int(np.floor(TRIM_FRACTION * values.size))
    if trim == 0:
        return float(np.mean(values))
    return float(np.mean(np.sort(values)[trim:-trim]))


class WavLMBranch:
    """fine-tune된 WavLM-SV(x-vector 512차원) + 선형 head. 조각 logit → 10% 절사 평균 → sigmoid."""

    def __init__(self, root: Path, device: str, remove_tone: bool):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.torch, self.device, self.remove_tone = torch, device, remove_tone
        self.processor = AutoFeatureExtractor.from_pretrained(root / "ssl", local_files_only=True)
        self.model = WavLMForXVector.from_pretrained(
            root / "ssl", local_files_only=True, use_safetensors=True
        ).float().to(device).eval()
        with np.load(root / "head/linear.npz") as head:
            self.weight = np.asarray(head["weight"], dtype=np.float64).reshape(-1)
            self.bias = float(np.asarray(head["bias"], dtype=np.float64).reshape(-1)[0])

    def _batch_inputs(self, pieces: list[np.ndarray]):
        """배치 안 최대 길이로 0-패딩한 뒤 feature extractor를 통과시킨다 (학습 시와 같은 방식)."""
        converted = [upsample_8k_to_16k(p) for p in pieces]
        width = max(MIN_XVECTOR_SAMPLES, max(len(c) for c in converted))
        padded = np.zeros((len(converted), width), dtype=np.float32)
        attention = np.zeros((len(converted), width), dtype=np.int64)
        for row, item in enumerate(converted):
            padded[row, :len(item)] = item
            attention[row, :max(len(item), MIN_XVECTOR_SAMPLES)] = 1
        values = self.processor(list(padded), sampling_rate=SSL_SAMPLE_RATE, return_tensors="pt", padding=False)["input_values"]
        return values.to(self.device), self.torch.as_tensor(attention, device=self.device)

    def predict(self, spans: list[np.ndarray]) -> float:
        if not spans:
            return 0.0
        signal = np.concatenate(spans).astype(np.float32)
        if self.remove_tone:
            signal = remove_masking_tone(signal)
        pieces = split_chunks(signal)
        logits = []
        for start in range(0, len(pieces), BATCH_SIZE):
            values, mask = self._batch_inputs(pieces[start:start + BATCH_SIZE])
            with self.torch.inference_mode():
                emb = self.model(input_values=values, attention_mask=mask,
                                 output_hidden_states=True, return_dict=True).embeddings
            logits.append(emb.float().cpu().numpy() @ self.weight + self.bias)
        return 1.0 / (1.0 + math.exp(-trimmed_mean(np.concatenate(logits))))


# ───────────────────────── TitaNet-L 분기 ─────────────────────────
def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


class TitaNetBranch:
    """fine-tune된 NeMo TitaNet-L. 신고자 음성 전체(최대 60초)에서 192차원 임베딩 1개 → 표준화 → 선형 head."""

    def __init__(self, root: Path, device: str):
        import torch
        from nemo.collections.asr.models import EncDecSpeakerLabelModel

        self.torch, self.device = torch, device
        self.model = EncDecSpeakerLabelModel.restore_from(
            str(root / "encoder/titanet_finetuned.nemo"), map_location=device
        ).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        with np.load(root / "head/linear.npz") as head:
            self.mean = np.asarray(head["scaler_mean"], dtype=np.float64)
            self.scale = np.asarray(head["scaler_population_std"], dtype=np.float64)
            self.coef = np.asarray(head["coef"], dtype=np.float64)[0]
            self.intercept = float(np.asarray(head["intercept"], dtype=np.float64)[0])

    @staticmethod
    def prepare(spans: list[np.ndarray]) -> np.ndarray | None:
        """신고자 구간을 이어 붙여 polyphase(kaiser 5.0)로 16 kHz 변환, 앞 60초만 사용.

        신고자 음성이 0.25초 미만이면 None (이 통화는 TitaNet 없이 WavLM 두 분기로만 판정)."""
        from scipy.signal import resample_poly

        if not spans:
            return None
        joined = np.concatenate(spans).astype(np.float32, copy=False)
        values = np.asarray(resample_poly(joined, up=2, down=1, window=("kaiser", 5.0)), dtype=np.float32)
        if values.size < TITANET_MIN_SAMPLES:
            return None
        return values[:TITANET_MAX_SAMPLES].copy()

    def predict_batch(self, waves: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        width = max(max(w.size, TITANET_MIN_SAMPLES) for w in waves)
        values = torch.zeros((len(waves), width), dtype=torch.float32, device=self.device)
        lengths = torch.empty((len(waves),), dtype=torch.long, device=self.device)
        for i, w in enumerate(waves):
            values[i, :w.size] = torch.from_numpy(w).to(self.device)
            lengths[i] = int(w.size)
        with torch.inference_mode():
            output = self.model(input_signal=values, input_signal_length=lengths)
            if isinstance(output, (tuple, list)):  # (logits, embeddings) → 마지막 2차원 이상 텐서 = 임베딩
                output = [t for t in output if torch.is_tensor(t) and t.ndim >= 2][-1]
            if output.ndim == 3 and output.shape[1] == 1:
                output = output[:, 0, :]
        emb = output.detach().float().cpu().numpy().astype(np.float64)
        return _sigmoid(((emb - self.mean) / self.scale) @ self.coef + self.intercept)


# ───────────────────────── 전체 추론 ─────────────────────────
def run(pairs: list[tuple[Path, Path]], ckpt: Path, device: str, log=print) -> tuple[np.ndarray, np.ndarray, dict]:
    """세 분기를 차례로 실행해 (분기별 확률 3×N, 결합 확률 N, 분기별 소요 시간)을 반환한다.

    GPU 메모리를 아끼려고 한 분기씩 올렸다가 내린다.
    """
    import gc
    import torch

    members, timings = [], {}

    def calls():
        for wav_path, label_path in pairs:
            yield caller_spans(decode_wav(wav_path), load_segments(label_path))

    for name, remove_tone in (("wavlm", False), ("mask_drop", True)):
        started = time.monotonic()
        branch = WavLMBranch(ckpt / name, device, remove_tone)
        probs = []
        for i, spans in enumerate(calls(), 1):
            probs.append(branch.predict(spans))
            if device == "mps":
                torch.mps.empty_cache()
            if i % 500 == 0 or i == len(pairs):
                log(f"[{name}] {i:,}/{len(pairs):,} calls, {time.monotonic() - started:.0f}s")
        members.append(np.asarray(probs, dtype=np.float64))
        timings[name] = time.monotonic() - started
        del branch
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    started = time.monotonic()
    branch = TitaNetBranch(ckpt / "titanet", device)
    probs = np.full(len(pairs), np.nan, dtype=np.float64)
    for begin in range(0, len(pairs), BATCH_SIZE):
        batch = pairs[begin:begin + BATCH_SIZE]
        waves = [TitaNetBranch.prepare(caller_spans(decode_wav(w), load_segments(l))) for w, l in batch]
        usable = [k for k, w in enumerate(waves) if w is not None]
        if usable:
            probs[[begin + k for k in usable]] = branch.predict_batch([waves[k] for k in usable])
        end = begin + len(batch)
        if end % 504 == 0 or end == len(pairs):
            log(f"[titanet] {end:,}/{len(pairs):,} calls, {time.monotonic() - started:.0f}s")
    members.append(probs)
    timings["titanet"] = time.monotonic() - started

    stacked = np.stack(members)
    weights = np.asarray(FUSION_WEIGHTS, dtype=np.float64)
    fused = weights @ np.nan_to_num(stacked, nan=0.0)
    # TitaNet을 못 돌린 통화(신고자 음성 0.25초 미만)는 WavLM 두 분기 가중치를 다시 합 1로 맞춘다.
    short = np.isnan(probs)
    fused[short] = (weights[:2] @ stacked[:2, short]) / weights[:2].sum()
    # 신고자 구간이 전혀 없는 통화는 학습 데이터 다수 클래스(여성)로 둔다.
    no_caller = np.array([not caller_spans(decode_wav(w), load_segments(l)) for w, l in pairs]) if short.any() else short
    fused[no_caller] = THRESHOLD
    if not np.all(np.isfinite(fused)):
        raise RuntimeError("non-finite probability")
    return stacked, fused, timings
