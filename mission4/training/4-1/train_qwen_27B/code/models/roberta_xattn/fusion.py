"""Additional audio paths for RobertaAudioXAttnClassifier, each from one line of multimodal-fusion work.

audio_aux  (Gradient Blending, Wang et al. CVPR 2020): an audio-only accum head on the shared cross-attention memory,
           trained with its own symptom loss; only the fused head is used for prediction.
private    (MISA, Hazarika et al. ACM MM 2020): an audio-specific projection of the raw AuT frames with its own accum
           head whose logits are added to the text head (late fusion), plus MISA's difference loss keeping the audio
           latent orthogonal to the text latent. Also gives the per-modality scores OGM-GE needs.
MAG        (Rahman et al. ACL 2020): a gated, norm-bounded shift of the token states after an early RoBERTa layer,
           conditioned on non-lexical statistics of the token's own utterance audio (per-mel log-mel mean and std).

Audio readouts are causal: the readout of prefix t uses the frames of utterances 1..t only (frames are ordered by
utterance), and a learned empty readout before any audio.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def audio_prefix_index(audio_utt: torch.Tensor, valid: torch.Tensor, n_prefixes: int) -> torch.Tensor:
    """[B, T] index of the readout of prefix t = 1..T in [empty slot, frames]: the number of valid frames of
    utterances <= t (frames of a row are in utterance order)."""
    t = torch.arange(1, n_prefixes + 1, device=audio_utt.device)
    return ((audio_utt[:, None, :] <= t[None, :, None]) & valid[:, None, :]).sum(-1)


def audio_readout(head, frames: torch.Tensor, valid: torch.Tensor, audio_utt: torch.Tensor,
                  n_prefixes: Optional[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Accumulation-head readout over audio frames [B, F, d] -> (logits, latent): per prefix [B, T, .] when
    n_prefixes is given, else over all frames of the row [B, .]. An empty slot (never gated in) leads the sequence
    so that a prefix without audio reads the head's initial latent."""
    frames = torch.cat([frames.new_zeros(frames.shape[0], 1, frames.shape[2]), frames], 1)
    valid = torch.cat([valid.new_zeros(valid.shape[0], 1), valid], 1)
    ends = None if n_prefixes is None else audio_prefix_index(audio_utt, valid[:, 1:], n_prefixes)
    latent = head.latent(frames, valid, ends)
    return head.cls(latent), latent


class MultimodalAdaptationGate(nn.Module):
    """MAG with one acoustic input: h + alpha * ReLU(W_g [h; a]) * (W_a a), alpha = min(beta * |h| / |H|, 1).
    W_a starts at zero and MAG's trailing LayerNorm is left out, so the pretrained text path is unchanged at
    initialisation. Tokens without audio (special tokens, utterances with no frames) are left untouched."""

    def __init__(self, d: int, audio_dim: int, beta: float = 0.5, dropout: float = 0.1):
        super().__init__()
        self.beta = float(beta)
        self.gate = nn.Linear(d + audio_dim, d)
        self.proj = nn.Linear(audio_dim, d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, a: torch.Tensor, has: torch.Tensor) -> torch.Tensor:
        a = a.to(h.dtype)
        shift = F.relu(self.gate(torch.cat([h, a], -1))) * self.proj(a)
        alpha = (self.beta * h.norm(dim=-1, keepdim=True) / shift.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        shift = self.drop(alpha.clamp(max=1.0) * shift)
        return h + shift * has[..., None].to(h.dtype)


def utterance_logmel_stats(feats: torch.Tensor, feat_lens: torch.Tensor) -> torch.Tensor:
    """Packed log-mels [sum T, 128] of several utterances -> per utterance [mean, std] over time [n, 256]."""
    if feat_lens.numel() == 0:
        return feats.new_zeros(0, 2 * (feats.shape[1] if feats.dim() == 2 and feats.shape[1] else 128))
    x = feats.float()
    seg = torch.repeat_interleave(torch.arange(len(feat_lens), device=x.device), feat_lens.to(x.device))
    n = feat_lens.to(x.device, torch.float32)[:, None]
    mean = torch.zeros(len(feat_lens), x.shape[1], device=x.device).index_add_(0, seg, x) / n
    var = torch.zeros_like(mean).index_add_(0, seg, (x - mean[seg]) ** 2) / n
    return torch.cat([mean, var.clamp_min(0).sqrt()], 1)


def token_utterance_features(stats: torch.Tensor, frame_utt: torch.Tensor, audio_idx: torch.Tensor,
                             audio_utt: torch.Tensor, text_utt: torch.Tensor):
    """Per text token the statistics of its own utterance's audio -> ([B, L, D], has [B, L]).
    stats [n, D] and frame_utt [sum frames] (packed utterance of every packed frame) come from encode_audio;
    audio_idx/audio_utt [B, F] locate a row's frames; text_utt [B, L] is each token's utterance (0 = special)."""
    B = audio_idx.shape[0]
    n_utt = int(max(int(text_utt.max()), int(audio_utt.max()))) + 1
    valid = audio_idx >= 0
    packed = torch.where(valid, frame_utt[audio_idx.clamp_min(0)], torch.full_like(audio_idx, -1))
    table = torch.full((B, n_utt), -1, dtype=torch.long, device=audio_idx.device)
    table.scatter_(1, torch.where(valid, audio_utt, torch.zeros_like(audio_utt)), packed)
    table[:, 0] = -1
    idx = table.gather(1, text_utt)
    has = idx >= 0
    if stats.shape[0] == 0:
        return stats.new_zeros(B, text_utt.shape[1], stats.shape[1]), has
    return stats[idx.clamp_min(0)] * has[..., None].to(stats.dtype), has


def difference_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """MISA difference loss: mean squared entries of A^T B for row-centred, L2-normalised [N, d] matrices."""
    a = F.normalize(a - a.mean(0, keepdim=True), dim=1)
    b = F.normalize(b - b.mean(0, keepdim=True), dim=1)
    return (a.T @ b).pow(2).mean()
