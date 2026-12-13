"""Qwen3.8-27B text member (trained as q38_text_s0 with train_qwen_cls.py --arch qwen35), inference only.

The language model of the image-text-to-text checkpoint is shipped already quantized (assets/qwen38_nf4, built by
convert_qwen38_nf4.py; vision tower and lm_head dropped): NF4 double-quant with bf16 compute on every nn.Linear, other
modules bf16. LoRA r16 / alpha 32 sits on the
token-mixing projections exactly as in training: q/k/v/o of the full-attention layers and in_proj_qkv / in_proj_z /
out_proj of the Gated DeltaNet layers. Readout: the hidden state at the last kept token of the newest utterance ->
Linear(5120, 9). Both layer types are causal, so the readout of utterance t depends only on utterances 1..t.
Needs transformers >= 5 (qwen3_5) and flash-linear-attention for the chunked delta-rule kernel.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig, inject_adapter_in_model

LORA_TARGET = r".*layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"


def load_text_model(path: str, device: str) -> nn.Module:
    """NF4 language model saved by convert_qwen38_nf4.py; its config.json carries the quantization settings."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    return Qwen3_5TextModel.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                            device_map={"": device}, attn_implementation="sdpa")


class Qwen35TextStreamClassifier(nn.Module):
    def __init__(self, path: str, n_classes: int = 9, lora_r: int = 16, device: str = "cuda:0"):
        super().__init__()
        self.decoder = load_text_model(path, device)
        inject_adapter_in_model(LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                           target_modules=LORA_TARGET), self.decoder)
        self.head = nn.Linear(self.decoder.config.hidden_size, n_classes).to(device=device, dtype=torch.float32)
        self.decoder.config.use_cache = False
        self.requires_grad_(False)
        self.device_ = torch.device(device)

    def trainable_names(self):
        return {n for n, _ in self.named_parameters() if "lora_" in n or n.startswith("head.")}

    def load_checkpoint_state(self, state: dict) -> None:
        """LoRA + head tensors of the training checkpoint; the key sets must match exactly."""
        own = dict(self.named_parameters())
        expected = self.trainable_names()
        missing, unexpected = expected - set(state), set(state) - expected
        if missing or unexpected:
            raise KeyError(f"checkpoint mismatch: missing {sorted(missing)[:3]}, unexpected {sorted(unexpected)[:3]}")
        with torch.no_grad():
            for n, t in state.items():
                own[n].copy_(t.to(own[n].device, own[n].dtype))

    def last_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[1, L] observed transcript tokens -> logits [9] at the last token."""
        ids = input_ids.to(self.device_)
        h = self.decoder(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        return self.head(h[0, -1].float())
