"""DCC 2026 Mission 4 call data: label/wav loading, train/dev split, per-call dataset.

A call is a list of utterances (sorted by startAt, as inference.py does). Every utterance of a call
carries the call-level symptom set as its target, matching how 4-1 scores every moment.
"""
from __future__ import annotations

import json
import os
import random
from math import gcd
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

SYMPTOM_CLASSES: List[str] = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
TARGET_SR = 16000


def load_waveform(path: str) -> np.ndarray:
    """16 kHz mono float32, same path as inference.py's load_waveform (soundfile + resample_poly)."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(int(sr), TARGET_SR)
        wav = resample_poly(wav, TARGET_SR // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def slice_audio(wav: np.ndarray, start_ms: int, end_ms: int) -> np.ndarray:
    """Same rounding/clipping as inference.py's Sample._slice."""
    a = max(0, int(round(start_ms / 1000.0 * TARGET_SR)))
    b = min(len(wav), int(round(end_ms / 1000.0 * TARGET_SR)))
    if b <= a:
        return np.zeros(0, dtype=np.float32)
    return wav[a:b].copy()


def load_label(path: str) -> Optional[dict]:
    """Sorted utterances + 9-class multi-hot target; None if the sample is excluded (empty symptom / no utterance)."""
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    gold = set(d.get("symptom") or [])
    y = np.array([c in gold for c in SYMPTOM_CLASSES], dtype=np.float32)
    utts = sorted(d.get("utterances") or [], key=lambda u: (int(u.get("startAt", 0)), int(u.get("endAt", 0))))
    if not y.any() or not utts:
        return None
    return {"utterances": utts, "y": y}


def list_stems(split_dir: str) -> List[str]:
    return sorted(fn[:-5] for fn in os.listdir(os.path.join(split_dir, "label")) if fn.endswith(".json"))


def make_dev_split(train_dir: str, out_path: str, dev_frac: float = 0.1, seed: int = 42) -> dict:
    """Random call-level dev split of the train folder, stored so every run uses the same split."""
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)
    stems = list_stems(train_dir)
    rng = random.Random(seed)
    dev = sorted(rng.sample(stems, int(round(len(stems) * dev_frac))))
    dev_set = set(dev)
    split = {"seed": seed, "dev_frac": dev_frac, "train": [s for s in stems if s not in dev_set], "dev": dev}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=0)
    return split


class CallDataset(Dataset):
    """One item = one call encoded utterance by utterance with `encoder` (models.qwen3_omni_cls.CallEncoder)."""

    def __init__(self, split_dir: str, stems: List[str], encoder):
        self.split_dir = split_dir
        self.encoder = encoder
        self.items = []
        for s in stems:
            lab = load_label(os.path.join(split_dir, "label", s + ".json"))
            if lab is not None:
                self.items.append((s, lab))
        # token count for length bucketing: audio 13 tok/s + tokenized text + speaker/audio-marker overhead
        texts = ["\n".join(str(u.get("text", "")) for u in lab["utterances"]) for _, lab in self.items]
        n_text = [len(x) for x in encoder.tokenizer(texts, add_special_tokens=False)["input_ids"]] if texts else []
        self.est_tokens = [int(13 * sum(max(0, int(u["endAt"]) - int(u["startAt"])) for u in lab["utterances"]) / 1000
                               + n_text[i] + 9 * len(lab["utterances"]))
                           for i, (_, lab) in enumerate(self.items)]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        stem, lab = self.items[i]
        wav = load_waveform(os.path.join(self.split_dir, "wav", stem + ".wav"))
        enc = self.encoder.encode_call(
            [(slice_audio(wav, int(u.get("startAt", 0)), int(u.get("endAt", 0))),
              int(u.get("speaker", -1)), str(u.get("text", ""))) for u in lab["utterances"]]
        )
        enc["y"] = torch.from_numpy(lab["y"])
        enc["stem"] = stem
        return enc


def token_budget_batches(est_tokens: List[int], max_tokens: int, seed: int) -> List[List[int]]:
    """Length-bucketed micro-batches: sort by (jittered) length, fill while B * longest <= max_tokens,
    then shuffle batch order. Padding waste stays small and every call appears exactly once."""
    rng = np.random.default_rng(seed)
    jitter = np.asarray(est_tokens) * rng.uniform(0.9, 1.1, len(est_tokens))
    batches, cur, cur_max = [], [], 0
    for i in np.argsort(jitter, kind="stable").tolist():
        m = max(cur_max, est_tokens[i])
        if cur and (len(cur) + 1) * m > max_tokens:
            batches.append(cur)
            cur, m = [], est_tokens[i]
        cur.append(i)
        cur_max = m
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches
