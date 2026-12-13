"""Qwen3-Omni-30B-A3B thinker trained with the team Qwen stream recipe (train_qwen_cls.py --arch omni).

Same state/optimizer interface as models.qwen_xattn.QwenAudioXAttnClassifier; forward takes a right-padded batch of
calls (dataset_frame.qwen_stream_dataset.collate_omni) and returns one logits tensor [T_i, 9] per call.
The thinker itself reads the audio: each utterance is <|audio_start|> <|audio_pad|>*n <|audio_end|> followed by its
" " + text tokens (dataset_frame.qwen_stream_dataset.OmniCallDataset), and the AuT frames of the utterance's own
segment fill its <|audio_pad|> slots (windowed per utterance, frozen). Readout: hidden at each utterance's last token.

LoRA r16 / alpha 32 / dropout 0.05 sits on the decoder attention q/k/v/o only. The recipe also adapts the MLP
(gate/up/down); every Omni decoder layer is a 128-expert MoE without a shared expert, so the MLP has no dense
projection to adapt (per-expert LoRA would add ~0.83B trainable parameters).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from models.qwen3_omni_cls.model import Qwen3OmniUtteranceClassifier

OMNI_REPO = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
OMNI_REVISION = "26291f793822fb6be9555850f06dfe95f2d7e695"


class OmniStreamClassifier(nn.Module):
    xattn_after = ()

    def __init__(self, repo: str = OMNI_REPO, revision: Optional[str] = OMNI_REVISION, n_classes: int = 9,
                 lora_r: int = 16, device: str = "cuda:0"):
        super().__init__()
        self.inner = Qwen3OmniUtteranceClassifier(repo, n_classes, lora_r=lora_r, lora_alpha=2 * lora_r,
                                                  lora_dropout=0.05, gradient_checkpointing=True, device=device,
                                                  head_type="last", revision=revision)
        head = self.inner.head  # recipe head init
        nn.init.zeros_(head.bias)
        nn.init.normal_(head.weight, std=0.01)

    def forward(self, input_ids, attention_mask, ends, feats=None, fmask=None):
        return self.inner(input_ids, attention_mask, ends, feats, fmask)

    def checkpoint_state(self) -> dict:
        return self.inner.trainable_state_dict()

    def load_checkpoint_state(self, state: dict, load_head: bool = True) -> None:
        if not load_head:
            raise ValueError("the Omni stream run has no pretraining stage to transfer from")
        self.inner.load_trainable_state_dict(state)

    def trainable_groups(self) -> dict:
        groups = {"text": [], "audio": [], "head": []}
        for n, p in self.inner.named_parameters():
            if p.requires_grad:
                groups["head" if n.startswith("head.") else "text"].append(p)
        return groups

    def branch_norms(self) -> dict:
        return {}
