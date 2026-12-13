"""Qwen3-8B-Base (NF4 + LoRA) streaming classifier with the audio injection of rx_align_accum_jacc.

Text path is the team recipe (m4_llm_stream.py): utterances joined as " " + text tokens (empty text ->
EOS), causal decoder, LoRA r16 on q/k/v/o/gate/up/down, hidden at each utterance end -> Linear(hidden, 9).

Audio path is the one of rx_align_accum_jacc, scaled to the decoder:
  - original Qwen3-Omni AuT (bf16, frozen) + LoRA r16 on its q/k/v/out/fc1/fc2, final output per utterance;
  - one shared Linear(2048 -> hidden) + LayerNorm adapter plus a zero-initialised in-utterance frame position
    embedding;
  - three cross-attention blocks (text query, audio key/value, then FFN; output projections zero-initialised) after
    decoder layers 18, 24 and 30 of 36 (RoBERTa: 12, 16, 20 of 24);
  - block-causal 'full' scope: a token of utterance u attends the frames of utterances 1..u.
With the causal decoder, the readout at the end of utterance t therefore depends only on utterances 1..t.

The blocks wrap the decoder layers (not forward hooks): the layers are gradient-checkpointed, and a hook would be
re-run without its audio context during backward recomputation.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from models.roberta_xattn.model import AUT_LORA_TARGETS, UtteranceCrossAttention, add_lora, gather_frames

QWEN_REPO = "Qwen/Qwen3-8B-Base"
QWEN_REVISION = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
XATTN_AFTER = (18, 24, 30)
TEXT_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_TRAINABLE_PREFIXES = ("xattn.", "adapter.", "frame_pos.", "head.")


def _trainable_key(name: str) -> bool:
    return "lora_" in name or name.startswith(_TRAINABLE_PREFIXES)


class _XAttnLayer(nn.Module):
    """Decoder layer followed by cross-attention block i of the owning classifier."""

    def __init__(self, layer: nn.Module, owner: "QwenAudioXAttnClassifier", index: int):
        super().__init__()
        self.layer = layer
        self.attention_type = layer.attention_type
        self.index = index
        self._owner = [owner]  # plain list: not a registered submodule (no cycle in the module tree)

    def forward(self, hidden_states, *args, **kwargs):
        return self._owner[0]._cross(self.index, self.layer(hidden_states, *args, **kwargs))


class QwenAudioXAttnClassifier(nn.Module):
    aut_shared_final = True  # AudioTextAdaptation interface: one shared final-AuT memory

    def __init__(self, model_name: str = QWEN_REPO, revision: Optional[str] = QWEN_REVISION, n_classes: int = 9,
                 use_audio: bool = True, lora_r: int = 16, aut_lora: int = 16,
                 xattn_after: Sequence[int] = XATTN_AFTER, max_frame_pos: int = 512, device: str = "cuda:0"):
        super().__init__()
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModel, BitsAndBytesConfig

        # Same construction order as the text recipe: base -> k-bit preparation -> LoRA -> head, then audio.
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_use_double_quant=True)
        kw = {"revision": revision} if revision else {}
        base = AutoModel.from_pretrained(model_name, quantization_config=bnb, dtype=torch.bfloat16,
                                         device_map={"": device}, **kw)
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
        self.net = get_peft_model(base, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                                   target_modules=TEXT_LORA_TARGETS))
        self.hidden_size = base.config.hidden_size
        self.head = nn.Linear(self.hidden_size, n_classes).to(device)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        self.model_name, self.revision = model_name, revision
        self.use_audio = bool(use_audio)
        self.audio_trainable = bool(use_audio and aut_lora)
        self._ctx = None
        self._unimodal_requested = False
        self._unimodal_hidden = None
        self.xattn_after = tuple(xattn_after) if use_audio else ()
        if use_audio:
            from dataset_frame.audio_cache import load_audio_tower

            cfg = base.config
            self.aut = load_audio_tower("cpu", torch.bfloat16)
            if aut_lora:
                add_lora(self.aut, aut_lora, AUT_LORA_TARGETS)
                self.aut.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.adapter = nn.Sequential(nn.Linear(self.aut.config.output_dim, self.hidden_size),
                                         nn.LayerNorm(self.hidden_size))
            self.frame_pos = nn.Embedding(max_frame_pos, self.hidden_size)
            nn.init.zeros_(self.frame_pos.weight)
            self.xattn = nn.ModuleList(UtteranceCrossAttention(self.hidden_size, cfg.num_attention_heads,
                                                               cfg.intermediate_size) for _ in self.xattn_after)
            for module in (self.aut, self.adapter, self.frame_pos, self.xattn):
                module.to(device)
            layers = self.net.base_model.model.layers
            for i, layer_no in enumerate(self.xattn_after):
                layers[layer_no - 1] = _XAttnLayer(layers[layer_no - 1], self, i)

    # -- audio --------------------------------------------------------------------------------------------
    def encode_audio(self, feats: torch.Tensor, feat_lens: torch.Tensor) -> list:
        """Packed log-mels [sum T, 128] -> [packed final AuT frames [sum F, 2048]]; utterances never mix."""
        from models.qwen3_omni_cls.model import run_audio_tower_layers

        if feat_lens.numel() == 0:
            return [feats.new_zeros((0, self.aut.config.output_dim), dtype=torch.bfloat16)]
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.audio_trainable):
            with torch.autocast("cuda", torch.bfloat16):
                x = feats.T.to(self.aut.conv_out.weight.dtype)
                return run_audio_tower_layers(self.aut, x, feat_lens, ("out",))

    def _cross(self, i: int, h: torch.Tensor) -> torch.Tensor:
        if i == 0 and self._unimodal_requested:
            self._unimodal_hidden = h
        if self._ctx is None:
            return h
        memory, allowed, row = self._ctx

        def block(h_, memory_, allowed_, row_):
            with torch.autocast("cuda", torch.bfloat16):
                return self.xattn[i](h_, memory_, allowed_, row_).to(h_.dtype)

        if self.training and torch.is_grad_enabled():
            return checkpoint(block, h, memory, allowed, row, use_reentrant=False)
        return block(h, memory, allowed, row)

    # -- forward ------------------------------------------------------------------------------------------
    def forward(self, input_ids, attention_mask, text_utt, audio_utt=None, audio_pos=None, feats=None, feat_lens=None,
                audio_idx=None, enc_feats=None, ends=None, return_hidden: bool = False, return_unimodal: bool = False):
        """input_ids/attention_mask/text_utt [B, L] (text_utt: 1-based utterance per token, 0 = padding).
        Audio: packed log-mels feats/feat_lens (or enc_feats from encode_audio), audio_idx [B, F] packed frame index
        (-1 = padding), audio_utt [B, F] utterance per frame (0 = padding), audio_pos [B, F] in-utterance position.
        ends [T]: readout positions of a single call (B = 1) -> logits [T, n_classes]."""
        if return_hidden and return_unimodal:
            raise ValueError("return_hidden and return_unimodal are mutually exclusive")
        self._unimodal_requested = return_unimodal
        self._unimodal_hidden = None
        try:
            if self.use_audio and audio_idx is not None and audio_idx.shape[1] > 0:
                src = enc_feats if enc_feats is not None else self.encode_audio(feats, feat_lens)
                frames = gather_frames(src[0], audio_idx).to(self.adapter[0].weight.dtype)
                memory = self.adapter(frames) + self.frame_pos(audio_pos)
                allowed = ((audio_utt[:, None, :] <= text_utt[:, :, None]) & (audio_utt[:, None, :] > 0)
                           & (text_utt[:, :, None] > 0) & (attention_mask[:, :, None] > 0))
                self._ctx = (memory, allowed, allowed.any(-1))
            h = self.net(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            if return_unimodal:
                if self._unimodal_hidden is None:
                    raise RuntimeError("first cross-attention layer did not capture the pre-fusion hidden state")
                return h, self._unimodal_hidden
            if return_hidden:
                return h
            if ends is None or h.shape[0] != 1:
                raise ValueError("classification readout needs ends for a single call")
            return self.head(h[0, ends].float())
        finally:
            self._ctx = None
            self._unimodal_requested = False
            self._unimodal_hidden = None

    # -- state --------------------------------------------------------------------------------------------
    def _frozen_encoder_keys(self) -> set:
        """Everything reloaded from public checkpoints (4-bit Qwen base, AuT base)."""
        return {k for k in self.state_dict() if not _trainable_key(k)}

    def checkpoint_state(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if _trainable_key(k)}

    def load_checkpoint_state(self, state: dict, load_head: bool = True) -> None:
        state = state if load_head else {k: v for k, v in state.items() if not k.startswith("head.")}
        own = self.state_dict()
        unexpected = [k for k in state if k not in own]
        expected = {k for k in own if _trainable_key(k) and (load_head or not k.startswith("head."))}
        missing = expected - set(state)
        if missing or unexpected:
            raise KeyError(f"checkpoint mismatch: missing {sorted(missing)[:3]}, unexpected {unexpected[:3]}")
        with torch.no_grad():
            for k, v in state.items():
                own[k].copy_(v.to(own[k].device, own[k].dtype))

    def trainable_groups(self) -> dict:
        """text LoRA / audio (AuT LoRA, adapter, frame position, cross-attention) / head."""
        groups = {"text": [], "audio": [], "head": []}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            key = "head" if n.startswith("head.") else "text" if n.startswith("net.") else "audio"
            groups[key].append(p)
        return groups

    def branch_norms(self):
        if not self.use_audio:
            return {}
        with torch.no_grad():
            return {f"xattn{i}": (round(float(b.o.weight.norm()), 4), round(float(b.ffn[-1].weight.norm()), 4))
                    for i, b in enumerate(self.xattn)}


def load_lm_head(model_name: str = QWEN_REPO, revision: Optional[str] = QWEN_REVISION,
                 device: str = "cuda:0") -> nn.Linear:
    """Frozen bf16 output projection of the base model (AutoModel drops it); used only by pretraining."""
    import json

    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    snap = snapshot_download(model_name, revision=revision, allow_patterns=["*.json", "*.safetensors"])
    with open(os.path.join(snap, "model.safetensors.index.json")) as f:
        shard = json.load(f)["weight_map"]["lm_head.weight"]
    with safe_open(os.path.join(snap, shard), "pt") as s:
        w = s.get_tensor("lm_head.weight")
    head = nn.Linear(w.shape[1], w.shape[0], bias=False, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        head.weight.copy_(w)
    return head.requires_grad_(False)
