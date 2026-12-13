"""Per-utterance Qwen3-Omni audio-tower (AuT) frame features, cached per call on the local SSD.

Layout under <out>/<split>/:
    <stem>.q.npy            int8 [F, 2048], frames of all utterances in (startAt, endAt) order
    <stem>.s.npy            fp16 [F], per-frame scale: frame = q * scale (scale = max|frame| / 127)
    index_<shard>.json      {stem: [frames of utterance 1, frames of utterance 2, ...]}

int8 because the extension disk (NTFS over fuse) reads and writes ~4-7 MB/s, too slow for training, and fp16 for
all 32,840 calls (~106 GB) does not fit the SSD; int8 is ~53 GB. Frame values are within about ±0.36, so the
rounding error is at most scale/2 (~0.0014).

Each utterance is cut and encoded on its own (own log-mel, own AuT windows), so the frames of utterance a
never depend on other utterances. Utterances shorter than one STFT window (25 ms) get 0 frames.

    CUDA_VISIBLE_DEVICES=0 python -m dataset_frame.audio_cache --split train --shard 0/2
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from math import gcd
from typing import Dict, List

import numpy as np
import torch
from scipy.signal import resample_poly
from safetensors import safe_open
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

from dataset_frame.dcc_dataset import TARGET_SR, list_stems, load_waveform, slice_audio
from models.qwen3_omni_cls.model import run_audio_tower, window_audio_attention

REPO = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
MIN_AUDIO_SAMPLES = 400  # same rule as models/qwen3_omni_cls/encoder.py
AUDIO_DIM = 2048
DEFAULT_OUT = "data/audio_cache_aut"
NARROWBAND_SR = 8000  # the calls are 8 kHz telephone audio; the 16 kHz waveforms are upsampled copies


def feature_extractor(aut_input: str = "wideband") -> WhisperFeatureExtractor:
    """AuT log-mel front end. 'wideband': the model's own 16 kHz Whisper features (128 mels over 0–8 kHz; for this
    telephone audio the 28 mels above 4 kHz carry no signal). 'narrowband': the same 100 Hz frame rate and 128 mels
    spread over 0–4 kHz of the 8 kHz signal (256-sample = 32 ms window: no empty mel filter, still shorter than the
    shortest 25 ms segment plus padding). Both give the same number of frames for a segment."""
    if aut_input == "wideband":
        return WhisperFeatureExtractor.from_pretrained(REPO)
    if aut_input != "narrowband":
        raise ValueError(f"unknown aut_input {aut_input!r}")
    import warnings

    from transformers.audio_utils import mel_filter_bank

    # WhisperFeatureExtractor always spans 0–8 kHz; at 8 kHz that leaves the upper filters empty (and warns), so its
    # filter bank is replaced right away.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="At least one mel filter has all zero values")
        fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=NARROWBAND_SR, hop_length=80, n_fft=256)
    fe.mel_filters = mel_filter_bank(num_frequency_bins=1 + fe.n_fft // 2, num_mel_filters=fe.feature_size,
                                     min_frequency=0.0, max_frequency=NARROWBAND_SR / 2,
                                     sampling_rate=NARROWBAND_SR, norm="slaney", mel_scale="slaney")
    return fe


def quantize(arr: np.ndarray):
    """fp32/fp16 [F, D] -> (int8 [F, D], fp16 scale [F])."""
    a = arr.astype(np.float32)
    scale = np.maximum(np.abs(a).max(1), 1e-8) / 127.0
    return np.clip(np.rint(a / scale[:, None]), -127, 127).astype(np.int8), scale.astype(np.float16)


def load_frames(cache_dir: str, split: str, stem: str, n: int) -> np.ndarray:
    """First n frames of a call, dequantised to fp16 [n, 2048]."""
    base = os.path.join(cache_dir, split, stem)
    q = np.load(base + ".q.npy", mmap_mode="r")[:n]
    s = np.load(base + ".s.npy", mmap_mode="r")[:n]
    return (q.astype(np.float32) * s.astype(np.float32)[:, None]).astype(np.float16)


def load_audio_tower(device: str = "cuda:0", dtype: torch.dtype = torch.float32) -> Qwen3OmniMoeAudioEncoder:
    """Build only the thinker audio tower and read its weights (first safetensors shard), frozen.

    FP32 with TF32 off by default: then a call's utterances encoded together match each utterance encoded alone
    (streaming) to ~1e-5; in BF16 batch composition changes frames by up to ~0.08 (values ~0.3)."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    from huggingface_hub import snapshot_download

    snap = snapshot_download(REPO, allow_patterns=["*.json"])
    cfg = AutoConfig.from_pretrained(REPO).thinker_config.audio_config
    cfg._attn_implementation = "sdpa"
    tower = Qwen3OmniMoeAudioEncoder._from_config(cfg, torch_dtype=dtype)
    with open(os.path.join(snap, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    prefix = "thinker.audio_tower."
    keys = [k for k in weight_map if k.startswith(prefix)]
    state = {}
    for shard in sorted({weight_map[k] for k in keys}):
        with safe_open(os.path.join(snap, shard), "pt") as s:
            for k in keys:
                if weight_map[k] == shard:
                    state[k[len(prefix):]] = s.get_tensor(k)
    missing, unexpected = tower.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"audio tower weights mismatch: missing {missing[:3]}, unexpected {unexpected[:3]}")
    return window_audio_attention(tower.to(device=device, dtype=dtype).eval().requires_grad_(False))


def utterance_logmels(wav: np.ndarray, utterances: List[dict], fe: WhisperFeatureExtractor) -> List[np.ndarray]:
    """Log-mel [128, T] per utterance of a 16 kHz waveform; None for segments shorter than MIN_AUDIO_SAMPLES.
    A feature extractor at another sampling rate (narrowband) gets each segment resampled to its rate."""
    out = []
    for u in utterances:
        seg = slice_audio(wav, int(u.get("startAt", 0)), int(u.get("endAt", 0)))
        if len(seg) < MIN_AUDIO_SAMPLES:
            out.append(None)
            continue
        if fe.sampling_rate != TARGET_SR:
            g = gcd(fe.sampling_rate, TARGET_SR)
            seg = resample_poly(seg, fe.sampling_rate // g, TARGET_SR // g).astype(np.float32)
        f = fe(seg, sampling_rate=fe.sampling_rate, padding="longest", truncation=False, return_attention_mask=True,
               return_tensors="np")
        out.append(f["input_features"][0, :, : int(f["attention_mask"][0].sum())].astype(np.float32))
    return out


@torch.no_grad()
def encode_logmels(tower: Qwen3OmniMoeAudioEncoder, mels: List[np.ndarray], device) -> List[np.ndarray]:
    """One batched AuT pass over a call's utterances -> per-utterance frame features (fp16)."""
    present = [m for m in mels if m is not None]
    if not present:
        return [np.zeros((0, AUDIO_DIM), np.float16) for _ in mels]
    lens = torch.tensor([m.shape[1] for m in present], device=device)
    dtype = next(tower.parameters()).dtype
    x = torch.cat([torch.as_tensor(m) for m in present], dim=1).to(device, dtype)  # [128, sum T]
    h = run_audio_tower(tower, x, lens)  # [sum frames, 2048]
    from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import _get_feat_extract_output_lengths

    counts = _get_feat_extract_output_lengths(lens).tolist()
    assert sum(counts) == h.shape[0], (sum(counts), h.shape)
    parts = iter(torch.split(h.float().cpu(), counts))
    return [next(parts).numpy().astype(np.float16) if m is not None else np.zeros((0, AUDIO_DIM), np.float16)
            for m in mels]


class _Calls(Dataset):
    def __init__(self, split_dir: str, stems: List[str]):
        self.split_dir, self.stems = split_dir, stems
        self.fe = WhisperFeatureExtractor.from_pretrained(REPO)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        stem = self.stems[i]
        with open(os.path.join(self.split_dir, "label", stem + ".json"), encoding="utf-8") as f:
            utts = sorted(json.load(f).get("utterances") or [],
                          key=lambda u: (int(u.get("startAt", 0)), int(u.get("endAt", 0))))
        wav = load_waveform(os.path.join(self.split_dir, "wav", stem + ".wav"))
        return stem, utterance_logmels(wav, utts, self.fe)


def load_index(cache_dir: str, split: str) -> Dict[str, List[int]]:
    """Merge all shard indexes of a split."""
    index = {}
    for p in sorted(glob.glob(os.path.join(cache_dir, split, "index_*.json"))):
        with open(p) as f:
            index.update(json.load(f))
    return index


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=["train", "test"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--shard", default="0/1", help="i/n: this process handles stems[i::n]")
    p.add_argument("--num_workers", type=int, default=8)
    args = p.parse_args()
    i, n = (int(x) for x in args.shard.split("/"))
    split_dir = os.path.join(args.data_root, args.split)
    out_dir = os.path.join(args.out, args.split)
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, f"index_{i}of{n}.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    stems = [s for s in list_stems(split_dir)[i::n] if s not in index]
    print(f"[cache] {args.split} shard {i}/{n}: {len(stems)} calls to encode ({len(index)} already done)", flush=True)

    device = torch.device("cuda:0")
    tower = load_audio_tower("cuda:0")
    loader = DataLoader(_Calls(split_dir, stems), batch_size=None, num_workers=args.num_workers, prefetch_factor=4)
    t0, frames = time.time(), 0
    for k, (stem, mels) in enumerate(loader):
        feats = encode_logmels(tower, mels, device)
        arr = np.concatenate(feats) if feats else np.zeros((0, AUDIO_DIM), np.float16)
        q, s = quantize(arr)
        np.save(os.path.join(out_dir, stem + ".q.npy"), q)
        np.save(os.path.join(out_dir, stem + ".s.npy"), s)
        index[stem] = [len(f) for f in feats]
        frames += len(arr)
        if (k + 1) % 500 == 0 or k + 1 == len(stems):
            with open(index_path, "w") as f:
                json.dump(index, f)
            el = time.time() - t0
            print(f"  {k + 1}/{len(stems)} calls, {frames} frames, {el / (k + 1):.3f} s/call, "
                  f"eta {(len(stems) - k - 1) * el / (k + 1) / 60:.0f} min", flush=True)
    with open(index_path, "w") as f:
        json.dump(index, f)
    print(f"[cache] done: {len(index)} calls indexed in {index_path}", flush=True)


if __name__ == "__main__":
    main()
