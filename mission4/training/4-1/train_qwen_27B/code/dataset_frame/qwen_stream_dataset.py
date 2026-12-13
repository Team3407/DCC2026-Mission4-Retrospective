"""Whole-call items for the Qwen streaming classifiers (team recipe m4_llm_stream.py).

Text: utterances sorted by (startAt, endAt); each contributes tokenizer(" " + text, add_special_tokens=False) (EOS if
empty); the call keeps its first ``maxlen`` text tokens; the readout of utterance t is at its last kept token, so an
utterance beyond the cap repeats the last kept position. Calls and their order come from ``load_targets``.

QwenCallDataset (text decoder, optional cross-attention audio): per utterance the Whisper log-mel of its own
segment, only for utterances with at least one kept token (later audio cannot reach any kept token). Every frame
carries its 1-based utterance and in-utterance position.

OmniCallDataset (Qwen3-Omni thinker): every utterance with a kept text token is
<|audio_start|> <|audio_pad|>*n <|audio_end|> + its kept text tokens, n = AuT frames of its own segment (no audio
block for segments shorter than one STFT window). The text cap is the same, so both see the same transcript.

TextCallDataset (Qwen3.5-family text decoder, packed like Omni): the kept text tokens alone, no audio.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset_frame.audio_cache import utterance_logmels
from dataset_frame.dcc_dataset import load_waveform
from dataset_frame.prefix_dataset import aut_frames, concat_feats
from tools.ledger.m4_format import load_targets


def build_items(tokenizer, label_dir: str, ids: Optional[set], maxlen: int = 1024):
    files, n_utt, gold = load_targets(str(label_dir), ids=ids)
    items = []
    for fn, n, g in zip(files, n_utt, gold):
        with open(Path(label_dir) / fn, encoding="utf-8") as f:
            d = json.load(f)
        us = sorted(d["utterances"], key=lambda q: (q["startAt"], q["endAt"]))
        ids_, utt, ends = [], [], []
        for u, q in enumerate(us, start=1):
            t = tokenizer(" " + str(q.get("text") or ""), add_special_tokens=False)["input_ids"] or [tokenizer.eos_token_id]
            ids_ += t
            utt += [u] * len(t)
            ends.append(min(len(ids_), maxlen) - 1)
        assert len(ends) == n, (fn, len(ends), n)
        items.append(dict(stem=fn[:-5], ids=ids_[:maxlen], utt=utt[:maxlen], ends=ends,
                          spans=[(int(q["startAt"]), int(q["endAt"])) for q in us], y=g.astype(np.float32)))
    return files, n_utt, gold, items


def prefix_item(item: dict, t: int) -> dict:
    """The item restricted to its first t utterances (as if the call had ended there)."""
    cut = item["ends"][t - 1] + 1
    return dict(item, ids=item["ids"][:cut], utt=item["utt"][:cut], ends=item["ends"][:t])


class QwenCallDataset(Dataset):
    def __init__(self, items: List[dict], wav_dir: Optional[str]):
        self.items, self.wav_dir = items, wav_dir
        self._fe = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        out = {"input_ids": torch.tensor([it["ids"]]), "attention_mask": torch.ones(1, len(it["ids"]), dtype=torch.long),
               "text_utt": torch.tensor([it["utt"]]), "ends": torch.tensor(it["ends"]),
               "y": torch.from_numpy(it["y"])}
        if self.wav_dir is None:
            return out
        if self._fe is None:
            from transformers import WhisperFeatureExtractor

            from dataset_frame.audio_cache import REPO
            self._fe = WhisperFeatureExtractor.from_pretrained(REPO)
        reach = max(it["utt"])  # last utterance with a kept token
        wav = load_waveform(os.path.join(self.wav_dir, it["stem"] + ".wav"))
        mels = utterance_logmels(wav, [{"startAt": a, "endAt": b} for a, b in it["spans"][:reach]], self._fe)
        feats = [None if m is None else np.ascontiguousarray(m.T) for m in mels]
        counts = [0 if f is None else aut_frames(len(f)) for f in feats]
        audio_utt = np.repeat(np.arange(1, reach + 1), counts)
        audio_pos = np.concatenate([np.arange(c) for c in counts]) if sum(counts) else np.zeros(0, np.int64)
        F = len(audio_utt)
        out.update(concat_feats(feats))
        out.update(audio_utt=torch.from_numpy(audio_utt)[None].long(),
                   audio_pos=torch.from_numpy(np.minimum(audio_pos, 511))[None].long(),
                   audio_idx=torch.arange(F)[None])
        return out


class OmniCallDataset(Dataset):
    def __init__(self, items: List[dict], wav_dir: str, tokenizer):
        self.items, self.wav_dir = items, wav_dir
        conv = tokenizer.convert_tokens_to_ids
        self.audio_start, self.audio_pad, self.audio_end = (conv("<|audio_start|>"), conv("<|audio_pad|>"),
                                                            conv("<|audio_end|>"))
        self._fe = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        """One encoded call: input_ids [L], ends [n_utt], mels (list of [128, T] log-mels in token order), y."""
        from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import _get_feat_extract_output_lengths

        if self._fe is None:
            from transformers import WhisperFeatureExtractor

            from dataset_frame.audio_cache import REPO
            self._fe = WhisperFeatureExtractor.from_pretrained(REPO)
        it = self.items[i]
        n = len(it["ends"])
        reach = max(it["utt"])
        text = [[] for _ in range(reach)]
        for token, u in zip(it["ids"], it["utt"]):
            text[u - 1].append(token)
        wav = load_waveform(os.path.join(self.wav_dir, it["stem"] + ".wav"))
        mels = utterance_logmels(wav, [{"startAt": a, "endAt": b} for a, b in it["spans"][:reach]], self._fe)
        ids, ends, feats = [], [], []
        for u in range(reach):
            if mels[u] is not None:
                n_tok = int(_get_feat_extract_output_lengths(torch.tensor(mels[u].shape[1])))
                ids += [self.audio_start] + [self.audio_pad] * n_tok + [self.audio_end]
                feats.append(mels[u])
            ids += text[u]
            ends.append(len(ids) - 1)
        ends += [ends[-1]] * (n - reach)
        return {"input_ids": torch.tensor(ids), "ends": torch.tensor(ends), "mels": feats,
                "y": torch.from_numpy(it["y"])}


class TextCallDataset(Dataset):
    def __init__(self, items: List[dict]):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        """One call in the collate_omni format with no audio: input_ids [L], ends [n_utt], mels [], y."""
        it = self.items[i]
        return {"input_ids": torch.tensor(it["ids"]), "ends": torch.tensor(it["ends"]), "mels": [],
                "y": torch.from_numpy(it["y"])}


def collate_omni(calls: List[dict]) -> dict:
    """Right-pad encoded calls (OmniCallDataset / TextCallDataset items) into one forward; audio segments of all calls
    in row-major token order (the order masked_scatter fills <|audio_pad|> slots)."""
    from models.qwen3_omni_cls.encoder import pad_features

    L = max(len(c["input_ids"]) for c in calls)
    ids = torch.zeros((len(calls), L), dtype=torch.long)
    attn = torch.zeros((len(calls), L), dtype=torch.long)
    for i, c in enumerate(calls):
        ids[i, :len(c["input_ids"])] = c["input_ids"]
        attn[i, :len(c["input_ids"])] = 1
    feats, fmask = pad_features([m for c in calls for m in c["mels"]])
    out = {"input_ids": ids, "attention_mask": attn, "ends": [c["ends"] for c in calls],
           "y": torch.stack([c["y"] for c in calls])}
    if feats is not None:
        out.update(feats=feats, fmask=fmask)
    return out
