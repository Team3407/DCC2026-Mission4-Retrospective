"""Qwen3-Omni-30B-A3B thinker (NF4, QLoRA) + per-utterance 9-way sigmoid head.

Heads (``head_type``):
- ``last``: Linear on the decoder hidden state at each utterance's last token.
- ``accum``: gated accumulation of a shared latent over every token so far (team ledger
  team bc-accum-tapt-sam recipe): h_t = (h0 + Σ_{s≤t} g_s v_s) / (1 + Σ_{s≤t} g_s),
  g = σ(W_g x), v = W_v x, then a LayerNorm-MLP classifier, read at each utterance's last token.
  Streaming needs only the two running sums (Σ g·v, Σ g).

The text decoder uses causal attention and the accumulation is a prefix sum, so the output at utterance t
has no path to later utterances. Whole-call evaluation reads all boundaries in one forward. This is not
bitwise equivalent to separate prefix/KV-cache inference: NF4/BF16 MoE outputs vary with batching/routing.
Rope positions for audio+text reduce to arange on all three axes (checked against get_rope_index).
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
from peft import LoraConfig, inject_adapter_in_model
from transformers import AutoConfig, BitsAndBytesConfig, Qwen3OmniMoeForConditionalGeneration

LORA_TARGET = r".*layers\.\d+\.self_attn\.(q|k|v|o)_proj"
HEAD_TYPES = ("last", "accum")


class GatedAccumHead(nn.Module):
    """Shared latent moved a little by every token: h_t = (h0 + Σ g·v) / (1 + Σ g), LayerNorm-MLP on top."""

    def __init__(self, hidden: int, n_classes: int, dim: int = 512):
        super().__init__()
        self.gate = nn.Linear(hidden, 1)
        self.value = nn.Linear(hidden, dim)
        self.h0 = nn.Parameter(torch.zeros(dim))
        self.classifier = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, n_classes))

    def forward(self, h: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """(B, L, H) hidden states -> (B, L, C) logits; position t only sums tokens <= t (padding gets g=0)."""
        g = torch.sigmoid(self.gate(h)).squeeze(-1) * attention_mask.to(h.dtype)
        num = self.h0 + torch.cumsum(g.unsqueeze(-1) * self.value(h), dim=1)
        den = 1.0 + torch.cumsum(g, dim=1)
        return self.classifier(num / den.unsqueeze(-1))


def window_audio_attention(tower: nn.Module) -> nn.Module:
    """Make the AuT audio encoder honour its per-audio windows with sdpa/eager attention.

    In transformers 4.57.3 Qwen3OmniMoeAudioEncoder.forward calls each layer as layer(hidden, cu_seqlens) without an
    attention mask; only flash_attention_2 uses cu_seqlens. With sdpa every frame then attends to every frame of the
    batch: other windows of the same utterance, later utterances of the call, other calls. This hook passes the
    block-diagonal window mask the class already defines (_prepare_attention_mask) to every layer.
    """
    cache = {}

    def hook(layer, args, kwargs):
        hidden, cu = args[0], args[1]
        key = (hidden.shape[0], hidden.dtype, tuple(cu.tolist()))
        if cache.get("key") != key:
            cache["key"], cache["mask"] = key, tower._prepare_attention_mask(hidden, cu)
        kwargs["attention_mask"] = cache["mask"]
        return args, kwargs

    for layer in tower.layers:
        layer.register_forward_pre_hook(hook, with_kwargs=True)
    return tower


def run_audio_tower(tower: nn.Module, x: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Final AuT output [sum frames, output_dim]; see run_audio_tower_layers."""
    return run_audio_tower_layers(tower, x, lens, ("out",))[0]


def run_audio_tower_layers(tower: nn.Module, x: torch.Tensor, lens: torch.Tensor, layers) -> list:
    """AuT forward that does not depend on what else is in the batch, returning several depths.

    x: [128, sum T] log-mels of several audios concatenated; lens: [n] mel lengths. layers: 1-based encoder layer
    numbers (hidden after that layer, [sum frames, d_model]) or "out" (final projected output, [sum frames,
    output_dim]); frames are in input order. The encoder pads every 100-frame chunk to the longest chunk of the
    batch, and its first conv turns padding into GELU(bias), so a batch of only short (<1 s) audios gives different
    tail frames than the same audios next to a longer one. A zero 1 s dummy audio is appended so chunks are always
    padded to 100 frames; its 13 output frames are dropped. With window_audio_attention the dummy sits in its own
    attention window.
    """
    from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import _get_feat_extract_output_lengths

    chunk = 2 * tower.n_window
    dummy = torch.zeros(x.shape[0], chunk, dtype=x.dtype, device=x.device)
    caught = {}
    hooks = [tower.layers[l - 1].register_forward_hook(lambda m, a, o, l=l: caught.__setitem__(l, o[0]))
             for l in layers if l != "out"]
    try:
        out = tower(torch.cat([x, dummy], 1),
                    feature_lens=torch.cat([lens, lens.new_tensor([chunk])])).last_hidden_state
    finally:
        for h in hooks:
            h.remove()
    n = out.shape[0] - int(_get_feat_extract_output_lengths(torch.tensor(chunk)))
    return [(out if l == "out" else caught[l])[:n] for l in layers]


class Qwen3OmniUtteranceClassifier(nn.Module):
    def __init__(self, repo: str, n_classes: int, lora_r: int = 16, lora_alpha: int = 32,
                 lora_dropout: float = 0.05, prior: Optional[torch.Tensor] = None,
                 gradient_checkpointing: bool = False, device: str = "cuda:0",
                 head_type: str = "last", head_dim: int = 512, revision: Optional[str] = None):
        super().__init__()
        kw = {"revision": revision} if revision else {}
        config = AutoConfig.from_pretrained(repo, **kw)
        config.enable_audio_output = False  # talker / code2wav are not built
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["audio_tower", "gate", "lm_head"],  # "gate" = MoE router (experts use gate_proj)
        )
        full = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            repo, config=config, quantization_config=bnb, dtype=torch.bfloat16,
            device_map={"": device}, attn_implementation="sdpa", **kw,
        )
        thinker = full.thinker
        del thinker.visual            # images/videos are never used
        thinker.lm_head = nn.Identity()  # only hidden states are read
        self.audio_tower = window_audio_attention(thinker.audio_tower)
        self.embed_tokens = thinker.get_input_embeddings()
        self.decoder = thinker.model
        self.audio_pad_id = config.thinker_config.audio_token_id
        for p in self.parameters():
            p.requires_grad_(False)

        inject_adapter_in_model(LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                           target_modules=LORA_TARGET), self.decoder)
        for n, p in self.decoder.named_parameters():
            p.requires_grad_("lora_" in n)

        hidden = config.thinker_config.text_config.hidden_size
        if head_type not in HEAD_TYPES:
            raise ValueError(f"head_type must be one of {HEAD_TYPES}, got {head_type!r}")
        self.head_type = head_type
        if head_type == "last":
            self.head = nn.Linear(hidden, n_classes)
            out_layer = self.head
        else:
            self.head = GatedAccumHead(hidden, n_classes, head_dim)
            out_layer = self.head.classifier[-1]
        self.head.to(device=device, dtype=torch.float32)
        if prior is not None:  # start from the class base rates
            nn.init.zeros_(out_layer.weight)
            with torch.no_grad():
                out_layer.bias.copy_(torch.logit(prior.clamp(1e-4, 1 - 1e-4)))
        if gradient_checkpointing:
            self.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.decoder.config.use_cache = False
        self.device_ = torch.device(device)

    # ------------------------------------------------------------------ inputs
    @torch.no_grad()
    def audio_features(self, feats: torch.Tensor, fmask: torch.Tensor) -> torch.Tensor:
        """Frozen audio encoder; every segment is windowed independently (no cross-utterance mixing)."""
        lens = fmask.sum(-1)
        x = feats.to(self.device_, torch.bfloat16).permute(0, 2, 1)[fmask.to(self.device_).bool()].permute(1, 0)
        return run_audio_tower(self.audio_tower, x, lens.to(self.device_))

    def embed(self, input_ids: torch.Tensor, feats: Optional[torch.Tensor], fmask: Optional[torch.Tensor]):
        """(B, L) ids -> (B, L, H) embeddings with audio features scattered into <|audio_pad|> slots."""
        ids = input_ids.to(self.device_)
        emb = self.embed_tokens(ids)
        if feats is not None:
            af = self.audio_features(feats, fmask).to(emb.dtype)
            mask = (ids == self.audio_pad_id).unsqueeze(-1).expand_as(emb)
            emb = emb.masked_scatter(mask, af)
        return emb

    @staticmethod
    def positions(start: int, length: int, batch: int, device) -> torch.Tensor:
        return torch.arange(start, start + length, device=device).view(1, 1, -1).expand(3, batch, -1)

    # ------------------------------------------------------------------ forward
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, ends: List[torch.Tensor],
                feats: Optional[torch.Tensor] = None, fmask: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """Right-padded calls (B, L) -> per-call utterance logits. Real tokens cannot attend to right
        padding or future tokens; floating-point MoE results can still vary with batch composition."""
        emb = self.embed(input_ids, feats, fmask)
        B, L = input_ids.shape
        h = self.decoder(inputs_embeds=emb, attention_mask=attention_mask.to(self.device_),
                         position_ids=self.positions(0, L, B, self.device_), use_cache=False).last_hidden_state
        if self.head_type == "last":
            return [self.head(h[i, e.to(self.device_)].float()) for i, e in enumerate(ends)]
        logits = self.head(h.float(), attention_mask.to(self.device_))
        return [logits[i, e.to(self.device_)] for i, e in enumerate(ends)]

    # ------------------------------------------------------------------ checkpoint (LoRA + head only)
    def trainable_state_dict(self) -> dict:
        return {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, sd: dict) -> None:
        missing = set(n for n, p in self.named_parameters() if p.requires_grad) - set(sd)
        if missing:
            raise KeyError(f"checkpoint misses {len(missing)} trainable tensors, e.g. {sorted(missing)[:3]}")
        own = dict(self.named_parameters())
        with torch.no_grad():
            for n, t in sd.items():
                own[n].copy_(t.to(own[n].device, own[n].dtype))
