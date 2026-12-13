"""Per-utterance input encoding for the Qwen3-Omni thinker.

Sequence = PREFIX + for each utterance: [<|audio_start|> <|audio_pad|>*n <|audio_end|>] + "{화자}: {text}\n".
Each utterance is encoded on its own (its own log-mel, its own token ids), so training on a whole call
and streaming one utterance at a time in Predictor.step() produce identical token/feature streams.
The classification head reads the hidden state at the last token of every utterance.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import Qwen3OmniMoeProcessor
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import _get_feat_extract_output_lengths

from dataset_frame.dcc_dataset import SYMPTOM_CLASSES, TARGET_SR

MIN_AUDIO_SAMPLES = 400  # one STFT window (25 ms); shorter/empty segments get no audio block
SYSTEM_PROMPT = ("119 구급 신고 통화입니다. 각 발화의 음성과 전사를 시간순으로 듣고 환자의 증상을 판단하십시오. "
                 f"증상 후보: {', '.join(SYMPTOM_CLASSES)}.")
SPEAKER_NAME = {0: "대원", 1: "신고자"}


class CallEncoder:
    def __init__(self, repo: str):
        processor = Qwen3OmniMoeProcessor.from_pretrained(repo)
        self.tokenizer = processor.tokenizer
        self.feature_extractor = processor.feature_extractor
        conv = self.tokenizer.convert_tokens_to_ids
        self.audio_start_id = conv("<|audio_start|>")
        self.audio_pad_id = conv("<|audio_pad|>")
        self.audio_end_id = conv("<|audio_end|>")
        self.prefix_ids = self.tokenizer(f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n",
                                         add_special_tokens=False)["input_ids"]

    def encode_utterance(self, audio: np.ndarray, speaker: int, text: str) -> Tuple[List[int], Optional[np.ndarray]]:
        """Token ids for one utterance and its log-mel (128, T) or None when the segment is too short."""
        feats = None
        ids: List[int] = []
        if len(audio) >= MIN_AUDIO_SAMPLES:
            fe = self.feature_extractor(audio, sampling_rate=TARGET_SR, padding="longest", truncation=False,
                                        return_attention_mask=True, return_tensors="np")
            feats = fe["input_features"][0, :, : int(fe["attention_mask"][0].sum())].astype(np.float32)
            n_tok = int(_get_feat_extract_output_lengths(torch.tensor(feats.shape[1])))
            ids += [self.audio_start_id] + [self.audio_pad_id] * n_tok + [self.audio_end_id]
        ids += self.tokenizer(f"{SPEAKER_NAME.get(speaker, '화자')}: {text}\n", add_special_tokens=False)["input_ids"]
        return ids, feats

    def encode_call(self, utterances: Sequence[Tuple[np.ndarray, int, str]]) -> dict:
        ids = list(self.prefix_ids)
        ends, feats = [], []
        for audio, speaker, text in utterances:
            u_ids, u_feat = self.encode_utterance(audio, speaker, text)
            ids += u_ids
            ends.append(len(ids) - 1)
            if u_feat is not None:
                feats.append(u_feat)
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "ends": torch.tensor(ends, dtype=torch.long),
                "feats": feats}


def pad_features(feats: List[np.ndarray]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """List of (128, T_i) log-mels (numpy or tensor) -> (N, 128, T_max) float tensor + (N, T_max) mask."""
    if not feats:
        return None, None
    t_max = max(f.shape[1] for f in feats)
    x = torch.zeros(len(feats), feats[0].shape[0], t_max, dtype=torch.float32)
    m = torch.zeros(len(feats), t_max, dtype=torch.long)
    for i, f in enumerate(feats):
        x[i, :, : f.shape[1]] = torch.as_tensor(f)
        m[i, : f.shape[1]] = 1
    return x, m


def collate_calls(calls: List[dict], pad_id: int = 0) -> dict:
    """Right-pad several encoded calls into one micro-batch. Audio segments of all calls are concatenated
    in row-major order, which is the order masked_scatter fills <|audio_pad|> positions."""
    L = max(len(c["input_ids"]) for c in calls)
    ids = torch.full((len(calls), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(calls), L), dtype=torch.long)
    for i, c in enumerate(calls):
        ids[i, : len(c["input_ids"])] = c["input_ids"]
        attn[i, : len(c["input_ids"])] = 1
    feats, fmask = pad_features([f for c in calls for f in c["feats"]])
    out = {"input_ids": ids, "attention_mask": attn, "ends": [c["ends"] for c in calls], "feats": feats, "fmask": fmask}
    if "y" in calls[0]:
        out["y"] = torch.stack([c["y"] for c in calls])
        out["stem"] = [c["stem"] for c in calls]
    return out
