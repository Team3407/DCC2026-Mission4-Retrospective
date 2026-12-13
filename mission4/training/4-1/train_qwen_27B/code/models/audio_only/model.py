"""Audio-only streaming symptom classifier: the rx_align_accum_jacc audio path with no text at all.

Per-utterance log-mels -> original Qwen3-Omni AuT (frozen bf16 base + LoRA r16, final 2048-d output; windows never
cross utterances) -> shared Linear(2048 -> 1024) + LayerNorm + zero-initialised in-utterance frame position (the
rx_align adapter) -> a learned start slot followed by the frames of utterances 1..N -> pre-LN Transformer encoder
(4 layers, 1024, 16 heads, FFN 4096, new) with the block-causal utterance mask of the text model: a frame sees the
start slot and the frames of its own and earlier utterances -> gated accumulation head (rx_align accum512) read at
the last frame of every utterance prefix. The readout of prefix t depends only on utterances 1..t; before any audio
it reads the start slot alone.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.roberta_xattn.model import AUT_LORA_TARGETS, AccumulationHead, add_lora, gather_frames, train_aut_frontend


class _Block(nn.Module):
    """Pre-LN Transformer encoder layer on SDPA with a boolean [B, 1, L, L] mask (no per-head mask copies)."""

    def __init__(self, d: int, heads: int, ffn: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.ffn(self.ln2(x)))


class AudioOnlyAccumClassifier(nn.Module):
    head_type = "accum"

    def __init__(self, n_classes: int = 9, aut_lora: int = 16, d: int = 1024, layers: int = 4, heads: int = 16,
                 ffn: int = 4096, accum_dim: int = 512, max_frame_pos: int = 512, dropout: float = 0.1,
                 aut_input: str = "wideband"):
        super().__init__()
        from dataset_frame.audio_cache import load_audio_tower

        if aut_input not in ("wideband", "narrowband"):
            raise ValueError(f"unknown aut_input {aut_input!r}")
        self.aut = load_audio_tower("cpu", torch.bfloat16)
        if aut_lora:
            add_lora(self.aut, aut_lora, AUT_LORA_TARGETS)
            self.aut.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if aut_input == "narrowband":
            train_aut_frontend(self.aut)
        self.audio_trainable = bool(aut_lora) or aut_input == "narrowband"
        self.adapter = nn.Sequential(nn.Linear(self.aut.config.output_dim, d), nn.LayerNorm(d))
        self.frame_pos = nn.Embedding(max_frame_pos, d)
        nn.init.zeros_(self.frame_pos.weight)
        self.start = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.start, std=0.02)
        self.blocks = nn.ModuleList(_Block(d, heads, ffn, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.head = AccumulationHead(d, n_classes, accum_dim)

    def encode_audio(self, feats: torch.Tensor, feat_lens: torch.Tensor) -> list:
        """Packed log-mels [sum T, 128] of several utterances -> [packed final AuT frames [sum frames, 2048]]."""
        from models.qwen3_omni_cls.model import run_audio_tower_layers

        with torch.set_grad_enabled(torch.is_grad_enabled() and self.audio_trainable):
            x = feats.T if feats.numel() else feats.new_zeros(self.aut.config.num_mel_bins, 0)
            return run_audio_tower_layers(self.aut, x.to(self.aut.conv_out.weight.dtype), feat_lens, ("out",))

    def forward(self, audio_utt, audio_pos, audio_idx, feats=None, feat_lens=None, enc_feats=None,
                prefix_ends: Optional[torch.Tensor] = None):
        """audio_utt/audio_pos/audio_idx [B, F] (utterance 1..N, in-utterance position, packed frame index, -1 =
        padding); prefix_ends [B, T] index of the readout in [start slot, frames] -> logits [B, T, n_classes]."""
        src = enc_feats if enc_feats is not None else self.encode_audio(feats, feat_lens)
        frames = self.adapter(gather_frames(src[0], audio_idx).to(self.adapter[0].weight.dtype))
        frames = frames + self.frame_pos(audio_pos)
        B = frames.shape[0]
        x = torch.cat([self.start.to(frames.dtype).expand(B, 1, -1), frames], 1)
        valid = torch.cat([audio_idx.new_ones(B, 1, dtype=torch.bool), audio_idx >= 0], 1)
        utt = torch.cat([audio_utt.new_zeros(B, 1), audio_utt], 1)
        # padding rows carry utterance 0 and so see the start slot only; they are never read out
        mask = (valid[:, None, :] & (utt[:, None, :] <= utt[:, :, None]))[:, None]
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, mask, use_reentrant=False)
            else:
                x = block(x, mask)
        return self.head(self.drop(self.norm(x).float()), valid, prefix_ends=prefix_ends)

    # -- train_xattn.py interface ------------------------------------------------------------------------------
    def new_parameters(self):
        return [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("head.")]

    def _frozen_encoder_keys(self) -> set:
        return {n for n, p in self.named_parameters() if n.startswith("aut.") and not p.requires_grad}

    def checkpoint_state(self) -> dict:
        frozen = self._frozen_encoder_keys()
        return {k: v for k, v in self.state_dict().items() if k not in frozen}

    def load_checkpoint_state(self, state: dict, load_head: bool = True) -> None:
        if not load_head:
            raise ValueError("the audio-only classifier has no pretraining stage to transfer from")
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = set(missing) - self._frozen_encoder_keys()
        if missing or unexpected:
            raise KeyError(f"checkpoint mismatch: missing {sorted(missing)[:3]}, unexpected {unexpected[:3]}")

    def branch_norms(self):
        return {}
