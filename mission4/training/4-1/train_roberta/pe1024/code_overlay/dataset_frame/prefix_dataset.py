"""Prefix samples for the RoBERTa + utterance-aligned audio cross-attention model.

A sample is (call, t): the first t utterances of a call, text and audio, with the call's symptom set as target.
Text follows the team rk_early input: utterance texts (sorted by startAt, endAt) joined by spaces, first 512
RoBERTa tokens, no speaker tags. Each text token gets the index a of the utterance its characters come from
(text_utt, 0 for special tokens); each audio frame gets the index a of its utterance (audio_utt).
The model only lets T_a attend to V_a.

Audio comes either from dataset_frame.audio_cache (frozen Qwen3-Omni AuT output, int8 cache) or, with wav_dir, as
per-utterance log-mels for an AuT that runs inside the model (trainable / multi-layer; see models/roberta_xattn).
"""
from __future__ import annotations

import json
import math
import os
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset_frame.audio_cache import (AUDIO_DIM, MIN_AUDIO_SAMPLES, feature_extractor, load_frames, load_index,
                                       utterance_logmels)
from dataset_frame.dcc_dataset import SYMPTOM_CLASSES, TARGET_SR, load_waveform, slice_audio

W2VBERT_REPO = "facebook/w2v-bert-2.0"

MAX_LEN = 512


def read_ids(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return f.read().split()


class Call:
    __slots__ = ("stem", "texts", "spans", "y", "counts", "offsets")

    def __init__(self, stem, texts, y, counts, spans=None):
        self.stem, self.texts, self.y, self.spans = stem, texts, y, spans
        self.counts = np.asarray(counts, dtype=np.int64)          # audio frames per utterance
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)])  # frame offset of utterance a (0-based)


def load_calls(split_dir: str, stems: Sequence[str], cache_dir: str, cache_split: str) -> List[Call]:
    """Calls in the given order. Utterances sorted by (startAt, endAt) like inference.py."""
    index = load_index(cache_dir, cache_split)
    calls = []
    for s in stems:
        with open(os.path.join(split_dir, "label", s + ".json"), encoding="utf-8") as f:
            d = json.load(f)
        utts = sorted(d.get("utterances") or [], key=lambda u: (int(u.get("startAt", 0)), int(u.get("endAt", 0))))
        gold = set(d.get("symptom") or [])
        y = np.array([c in gold for c in SYMPTOM_CLASSES], dtype=np.float32)
        if not y.any() or not utts:
            continue
        counts = index[s]
        if len(counts) != len(utts):
            raise ValueError(f"{s}: cache has {len(counts)} utterances, label has {len(utts)}")
        calls.append(Call(s, [str(u.get("text", "")) for u in utts], y, counts,
                          [(int(u.get("startAt", 0)), int(u.get("endAt", 0))) for u in utts]))
    return calls


def encode_text(tokenizer, texts: Sequence[str], max_len: int = MAX_LEN, block_causal: bool = False):
    """Encode joined utterances and their 1-based token-to-utterance alignment.

    The causal form uses one CLS followed by content tokens only. Omitting the final SEP
    keeps every utterance prefix token-identical to the corresponding longer prefix.
    """
    joined, spans = "", []
    for t in texts:
        if joined:
            joined += " "
        start = len(joined)
        joined += t
        spans.append((start, len(joined)))
    if block_causal:
        if max_len < 1 or tokenizer.cls_token_id is None:
            raise ValueError("block-causal text requires max_len >= 1 and a tokenizer CLS token")
        if max_len == 1:
            ids, offsets = [tokenizer.cls_token_id], [(0, 0)]
        else:
            enc = tokenizer(joined, truncation=True, max_length=max_len - 1, return_offsets_mapping=True,
                            add_special_tokens=False)
            ids = [tokenizer.cls_token_id, *enc["input_ids"]]
            offsets = [(0, 0), *enc["offset_mapping"]]
    else:
        enc = tokenizer(joined, truncation=True, max_length=max_len, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
    starts = np.array([s for s, _ in spans])
    text_utt = [0 if b <= a else int(np.searchsorted(starts, a, side="right")) for a, b in offsets]
    return ids, text_utt


class PrefixDataset(Dataset):
    """Items are (call index, t). audio_mode: 'none' (no audio), 'aligned' (own audio), 'shuffled' (donor call).
    Without wav_dir the audio is cached AuT frames. With wav_dir it is per-utterance encoder input features of
    utterances 1..t for an encoder inside the model: feature 'aut' (Whisper log-mel [T, 128], 100/s; aut_input
    'wideband' 0–8 kHz or 'narrowband' 0–4 kHz, see audio_cache.feature_extractor) or 'w2vbert' (SeamlessM4T fbank
    [T, 160], 50/s)."""

    def __init__(self, calls: List[Call], samples: List[tuple], tokenizer, cache_dir: str, cache_split: str,
                 audio_mode: str = "aligned", donors: Optional[List[int]] = None, max_frame_pos: int = 512,
                 wav_dir: Optional[str] = None, feature: str = "aut", block_causal_text: bool = False,
                 aut_input: str = "wideband", max_text_len: int = MAX_LEN, mention_hazard: bool = False):
        assert audio_mode in ("none", "aligned", "shuffled")
        assert audio_mode != "shuffled" or donors is not None
        assert feature in ("aut", "w2vbert"), feature
        assert aut_input in ("wideband", "narrowband"), aut_input
        self.calls, self.samples, self.tok = calls, samples, tokenizer
        self.cache_dir, self.cache_split, self.wav_dir, self.feature = cache_dir, cache_split, wav_dir, feature
        self.audio_mode, self.donors, self.max_frame_pos = audio_mode, donors, max_frame_pos
        self.block_causal_text = block_causal_text
        self.aut_input = aut_input
        if max_text_len < 1:
            raise ValueError("max_text_len must include CLS and be positive")
        self.max_text_len = max_text_len
        if mention_hazard:
            from m4_hazard import encode_targets

            self.hazard_targets = [encode_targets(c.texts, c.y) for c in calls]
        else:
            self.hazard_targets = None
        self._fe = None

    def __len__(self):
        return len(self.samples)

    def frame_labels(self, counts, t: int):
        """Utterance index (1..t) and clipped in-utterance position of the frames of utterances 1..t, given the
        encoder frames per utterance."""
        counts = np.asarray(counts[:t], dtype=np.int64)
        utt = np.repeat(np.arange(1, t + 1), counts)
        pos = np.concatenate([np.arange(c) for c in counts]) if counts.sum() else np.zeros(0, np.int64)
        return utt, np.minimum(pos, self.max_frame_pos - 1)

    def features(self, src: Call, t: int):
        """Encoder input features [T, D] of utterances 1..t of src (None = too short) and encoder frames per
        utterance."""
        if self._fe is None:
            if self.feature == "aut":
                self._fe = feature_extractor(self.aut_input)
            else:
                from transformers import SeamlessM4TFeatureExtractor
                self._fe = SeamlessM4TFeatureExtractor.from_pretrained(W2VBERT_REPO)
        wav = load_waveform(os.path.join(self.wav_dir, src.stem + ".wav"))
        spans = [{"startAt": a, "endAt": b} for a, b in src.spans[:t]]
        if self.feature == "aut":
            feats = [None if m is None else m.T for m in utterance_logmels(wav, spans, self._fe)]
            counts = [0 if f is None else aut_frames(len(f)) for f in feats]
        else:
            feats = utterance_fbanks(wav, spans, self._fe)
            counts = [0 if f is None else len(f) for f in feats]
        return feats, counts

    def _audio(self, src: Call, t: int) -> dict:
        """Audio of utterances 1..t of `src`. A shuffled donor with fewer than t utterances gives audio only for its
        own utterances; later text stays text-only."""
        t = min(t, len(src.texts))
        if self.wav_dir:
            feats, counts = self.features(src, t)
            utt, pos = self.frame_labels(counts, t)
            return {"feats": feats, "frames": counts, "audio_utt": utt, "audio_pos": pos}
        utt, pos = self.frame_labels(src.counts, t)
        return {"audio": load_frames(self.cache_dir, self.cache_split, src.stem, src.offsets[t]), "audio_utt": utt,
                "audio_pos": pos}

    def __getitem__(self, i):
        ci, t = self.samples[i]
        call = self.calls[ci]
        ids, text_utt = encode_text(self.tok, call.texts[:t], max_len=self.max_text_len,
                                    block_causal=self.block_causal_text)
        item = {"input_ids": ids, "text_utt": text_utt, "y": call.y, "call": ci, "t": t}
        if self.audio_mode != "none":
            src = self.calls[self.donors[ci]] if self.audio_mode == "shuffled" else call
            item.update(self._audio(src, t))
        return item


class AccumCallDataset(PrefixDataset):
    """One full call per item, with causal text and a readout endpoint for every observed utterance prefix."""

    def __getitem__(self, i):
        ci, _ = self.samples[i]
        call = self.calls[ci]
        t = len(call.texts)
        ids, text_utt = encode_text(self.tok, call.texts, max_len=self.max_text_len,
                                    block_causal=self.block_causal_text)
        ends = np.zeros(t, dtype=np.int64)
        last, cursor = 0, 0
        for utt in range(1, t + 1):
            while cursor < len(text_utt) and text_utt[cursor] <= utt:
                if text_utt[cursor] > 0:
                    last = cursor
                cursor += 1
            ends[utt - 1] = last
        item = {"input_ids": ids, "text_utt": text_utt, "prefix_ends": ends,
                "y": call.y, "call": ci, "t": t}
        if self.hazard_targets is not None:
            item["hazard_targets"] = self.hazard_targets[ci]
        if self.audio_mode != "none":
            src = self.calls[self.donors[ci]] if self.audio_mode == "shuffled" else call
            item.update(self._audio(src, t))
        return item


class AudioCallDataset(PrefixDataset):
    """Audio only: one full call per item, no text. The model sequence is a start slot followed by the encoder frames
    of utterances 1..N; prefix_ends[t - 1] indexes the last frame of the latest utterance <= t that has audio, or the
    start slot (0) before any audio."""

    def __getitem__(self, i):
        ci, _ = self.samples[i]
        call = self.calls[ci]
        t = len(call.texts)
        src = self.calls[self.donors[ci]] if self.audio_mode == "shuffled" else call
        item = {"y": call.y, "call": ci, "t": t, **self._audio(src, t)}
        counts = np.zeros(t, dtype=np.int64)
        counts[:len(item["frames"])] = item["frames"]
        item["prefix_ends"] = np.cumsum(counts)
        return item


def accum_call_samples(calls: List[Call], seed: int) -> List[tuple]:
    """One shuffled full-call training sample per fit call and epoch."""
    order = np.random.default_rng(seed).permutation(len(calls))
    return [(int(ci), len(calls[int(ci)].texts)) for ci in order]


def train_samples(calls: List[Call], seed: int, k: int = 2) -> List[tuple]:
    """rk_early sampling for one epoch: per call one t ~ U{1..N} and one t ~ U{1..ceil(N/2)}, shuffled."""
    rng = np.random.default_rng(seed)
    out = []
    for ci, c in enumerate(calls):
        n = len(c.texts)
        out.append((ci, int(rng.integers(1, n + 1))))
        for _ in range(k - 1):
            out.append((ci, int(rng.integers(1, math.ceil(n / 2) + 1))))
    order = rng.permutation(len(out))
    return [out[j] for j in order]


def all_prefixes(calls: List[Call]) -> List[tuple]:
    """Every (call, t), t = 1..N, call-major — the row order of the ledger probability files."""
    return [(ci, t) for ci, c in enumerate(calls) for t in range(1, len(c.texts) + 1)]


def shuffle_donors(calls: List[Call], seed: int = 0) -> List[int]:
    """X1-shuf: each call takes the audio of another call with the same number of utterances (V_a of the donor's
    utterance a), so the alignment structure is kept but the audio content is unrelated. If no other call has the
    same count, the nearest larger count is used, else the nearest smaller one."""
    rng = np.random.default_rng(seed)
    by_n = {}
    for ci, c in enumerate(calls):
        by_n.setdefault(len(c.texts), []).append(ci)
    sizes = sorted(by_n)
    donors = []
    for ci, c in enumerate(calls):
        n = len(c.texts)
        cands = [d for d in by_n[n] if d != ci]
        if not cands:
            larger = [s for s in sizes if s > n]
            cands = by_n[larger[0] if larger else max(s for s in sizes if s < n)]
        donors.append(int(rng.choice(cands)))
    return donors


def collate_prefix(items: List[dict], pad_id: int) -> dict:
    B = len(items)
    L = max(len(x["input_ids"]) for x in items)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    tu = torch.zeros((B, L), dtype=torch.long)
    for i, x in enumerate(items):
        n = len(x["input_ids"])
        ids[i, :n] = torch.tensor(x["input_ids"])
        att[i, :n] = 1
        tu[i, :n] = torch.tensor(x["text_utt"])
    out = {"input_ids": ids, "attention_mask": att, "text_utt": tu,
           "y": torch.from_numpy(np.stack([x["y"] for x in items])),
           "call": torch.tensor([x["call"] for x in items]), "t": torch.tensor([x["t"] for x in items])}
    if "audio_utt" in items[0]:
        F = max(1, max(len(x["audio_utt"]) for x in items))  # >= 1 key per row for attention
        auu = torch.zeros((B, F), dtype=torch.long)
        aup = torch.zeros((B, F), dtype=torch.long)
        for i, x in enumerate(items):
            n = len(x["audio_utt"])
            auu[i, :n] = torch.from_numpy(x["audio_utt"])
            aup[i, :n] = torch.from_numpy(x["audio_pos"])
        out.update(audio_utt=auu, audio_pos=aup)
    if "audio" in items[0]:
        au = torch.zeros((B, F, AUDIO_DIM), dtype=torch.float16)
        for i, x in enumerate(items):
            au[i, :len(x["audio"])] = torch.from_numpy(x["audio"])
        out["audio"] = au
    if "feats" in items[0]:
        out.update(collate_feats([x["feats"] for x in items], [x["frames"] for x in items], F))
    return out


def collate_accum_calls(items: List[dict], pad_id: int) -> dict:
    """Pad per-call prefix endpoints; prefix_mask identifies valid utterance readouts."""
    out = collate_prefix(items, pad_id)
    max_prefixes = max(len(x["prefix_ends"]) for x in items)
    ends = torch.zeros((len(items), max_prefixes), dtype=torch.long)
    mask = torch.zeros((len(items), max_prefixes), dtype=torch.bool)
    for i, item in enumerate(items):
        n = len(item["prefix_ends"])
        ends[i, :n] = torch.from_numpy(item["prefix_ends"])
        mask[i, :n] = True
    out["prefix_ends"] = ends
    out["prefix_mask"] = mask
    if "hazard_targets" in items[0]:
        target = torch.zeros((len(items), max_prefixes, 28), dtype=torch.float32)
        for i, item in enumerate(items):
            target[i, :len(item["hazard_targets"])] = torch.from_numpy(item["hazard_targets"])
        out["hazard_targets"] = target
    return out


def collate_audio_calls(items: List[dict], pad_id: Optional[int] = None) -> dict:
    """AudioCallDataset batch: packed encoder inputs, per-row frame labels, padded prefix readouts. pad_id is unused
    (same signature as the text collators)."""
    del pad_id
    B = len(items)
    F = max(1, max(len(x["audio_utt"]) for x in items))
    auu = torch.zeros((B, F), dtype=torch.long)
    aup = torch.zeros((B, F), dtype=torch.long)
    for i, x in enumerate(items):
        n = len(x["audio_utt"])
        auu[i, :n] = torch.from_numpy(x["audio_utt"])
        aup[i, :n] = torch.from_numpy(x["audio_pos"])
    max_prefixes = max(len(x["prefix_ends"]) for x in items)
    ends = torch.zeros((B, max_prefixes), dtype=torch.long)
    mask = torch.zeros((B, max_prefixes), dtype=torch.bool)
    for i, x in enumerate(items):
        n = len(x["prefix_ends"])
        ends[i, :n] = torch.from_numpy(x["prefix_ends"])
        mask[i, :n] = True
    out = {"audio_utt": auu, "audio_pos": aup, "prefix_ends": ends, "prefix_mask": mask,
           "y": torch.from_numpy(np.stack([x["y"] for x in items])),
           "call": torch.tensor([x["call"] for x in items]), "t": torch.tensor([x["t"] for x in items])}
    return out | collate_feats([x["feats"] for x in items], [x["frames"] for x in items], F)


def aut_frames(mel_len: int) -> int:
    """AuT output frames for a log-mel of mel_len frames (transformers _get_feat_extract_output_lengths)."""
    feat = (mel_len % 100 - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (mel_len // 100) * 13


def utterance_fbanks(wav: np.ndarray, utterances: List[dict], fe) -> List[Optional[np.ndarray]]:
    """w2v-BERT 2.0 input per utterance: SeamlessM4T 80-bin fbank, 2 frames stacked -> [T, 160] at 50 frames/s;
    None for segments shorter than MIN_AUDIO_SAMPLES or without a full stacked frame."""
    out = []
    for u in utterances:
        seg = slice_audio(wav, int(u.get("startAt", 0)), int(u.get("endAt", 0)))
        f = None
        if len(seg) >= MIN_AUDIO_SAMPLES:
            f = fe(seg, sampling_rate=TARGET_SR, return_tensors="np")["input_features"][0].astype(np.float32)
        out.append(f if f is not None and len(f) else None)
    return out


def concat_feats(feats: List[Optional[np.ndarray]]) -> dict:
    """Per-utterance encoder inputs [T, D] (None = no frames) concatenated in order: feats [sum T, D], feat_lens [n]
    (feats [0, 0] if no utterance has audio)."""
    feats = [f for f in feats if f is not None]
    cat = torch.from_numpy(np.concatenate(feats, 0)) if feats else torch.zeros((0, 0))
    return {"feats": cat, "feat_lens": torch.tensor([len(f) for f in feats], dtype=torch.long)}


def collate_feats(per_sample: List[List[Optional[np.ndarray]]], frames: List[List[int]], F: int) -> dict:
    """Encoder inputs of all utterances of all samples for one encoder pass, and for every sample row the packed
    index of its encoder frames (audio_idx [B, F], -1 = padding)."""
    idx = torch.full((len(per_sample), F), -1, dtype=torch.long)
    start = 0
    for i, counts in enumerate(frames):
        n = int(sum(counts))
        idx[i, :n] = torch.arange(start, start + n)
        start += n
    return concat_feats([f for fs in per_sample for f in fs]) | {"audio_idx": idx}
