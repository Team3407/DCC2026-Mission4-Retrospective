"""Qwen3.5-family text decoder (default Qwen3.8-27B) trained with the Omni stream recipe, text only
(train_qwen_cls.py --arch qwen35).

Same interface as models.qwen3_omni_cls.stream.OmniStreamClassifier: forward takes a right-padded batch of calls
(dataset_frame.qwen_stream_dataset.collate_omni over TextCallDataset items) and returns one logits tensor [T_i, 9]
per call. Input: each utterance's " " + text tokens only (no audio, no speaker tags, no prompt); readout: the hidden
state at each utterance's last token -> Linear(hidden, 9) (zero bias, N(0, 0.01) weight).

Model: the language model of the checkpoint (vision tower and lm_head dropped after loading), NF4 double-quant with
bf16 compute on every nn.Linear, other modules bf16, no prepare_model_for_kbit_training, gradient checkpointing.
LoRA r16 / alpha 32 / dropout 0.05 on the token-mixing projections, as the Omni recipe adapts attention only:
q/k/v/o of the full-attention layers and in_proj_qkv / in_proj_z / out_proj of the Gated DeltaNet layers (3 of every
4 layers). The scalar-per-head in_proj_a / in_proj_b, the MLP, embeddings and norms stay frozen.

Both layer types are causal and padding sits on the right, so the readout of utterance t depends only on tokens of
utterances 1..t. Needs transformers >= 5 (qwen3_5); flash-linear-attention supplies the chunked delta-rule kernel.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
from peft import LoraConfig, inject_adapter_in_model

QWEN35_REPO = "Qwen/Qwen3.8-27B"
QWEN35_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
LORA_TARGET = r".*layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"


def load_text_model(repo: str, revision: Optional[str], device: str) -> nn.Module:
    """NF4 language model of an image-text-to-text Qwen3.5 checkpoint; the vision tower and lm_head are dropped."""
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
    full = AutoModelForImageTextToText.from_pretrained(repo, revision=revision, quantization_config=bnb,
                                                       dtype=torch.bfloat16, device_map={"": device},
                                                       attn_implementation="sdpa")
    text = full.model.language_model
    del full
    torch.cuda.empty_cache()
    return text


class Qwen35TextStreamClassifier(nn.Module):
    xattn_after = ()

    def __init__(self, repo: str = QWEN35_REPO, revision: Optional[str] = QWEN35_REVISION, n_classes: int = 9,
                 lora_r: int = 16, device: str = "cuda:0"):
        super().__init__()
        self.decoder = load_text_model(repo, revision, device)
        for p in self.decoder.parameters():
            p.requires_grad_(False)
        inject_adapter_in_model(LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                           target_modules=LORA_TARGET), self.decoder)
        for n, p in self.decoder.named_parameters():
            p.requires_grad_("lora_" in n)
        self.head = nn.Linear(self.decoder.config.hidden_size, n_classes).to(device=device, dtype=torch.float32)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        self.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.decoder.config.use_cache = False
        self.device_ = torch.device(device)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, ends: List[torch.Tensor],
                feats=None, fmask=None) -> List[torch.Tensor]:
        """Right-padded calls (B, L) -> per-call utterance logits [T_i, 9]."""
        if feats is not None:
            raise ValueError("the qwen35 stream classifier is text only")
        h = self.decoder(input_ids=input_ids.to(self.device_), attention_mask=attention_mask.to(self.device_),
                         use_cache=False).last_hidden_state
        return [self.head(h[i, e.to(self.device_)].float()) for i, e in enumerate(ends)]

    def checkpoint_state(self) -> dict:
        return {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}

    def load_checkpoint_state(self, state: dict, load_head: bool = True) -> None:
        if not load_head:
            raise ValueError("the qwen35 stream run has no pretraining stage to transfer from")
        own = {n: p for n, p in self.named_parameters() if p.requires_grad}
        missing, unexpected = set(own) - set(state), set(state) - set(own)
        if missing or unexpected:
            raise KeyError(f"checkpoint mismatch: missing {sorted(missing)[:3]}, unexpected {sorted(unexpected)[:3]}")
        with torch.no_grad():
            for n, t in state.items():
                own[n].copy_(t.to(own[n].device, own[n].dtype))

    def trainable_groups(self) -> dict:
        groups = {"text": [], "audio": [], "head": []}
        for n, p in self.named_parameters():
            if p.requires_grad:
                groups["head" if n.startswith("head.") else "text"].append(p)
        return groups

    def branch_norms(self) -> dict:
        return {}
