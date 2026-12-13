"""RoBERTa-large + audio cross-attention, initialized from a public encoder or a team classifier.

Text path: encoder -> [CLS] -> Dropout(0.1) -> Linear(1024, 9), or an accumulation head.
Public initialization loads the encoder weights directly; a team checkpoint is a separate, exclusive source.
After layers 12, 16 and 20, text tokens attend to audio: scope 'utterance' means own-utterance frames;
scope 'full' means all frames of utterances 1..t. Tokens without audio are left
untouched by the block. The attention output projection and the last FFN layer start at zero, so at initialisation
the output equals the text-only model exactly. (Flamingo-style scalar tanh gates at 0 did not open within one epoch:
with the gate at 0 the branch weights get no gradient; tanh(gate) stayed within ±3e-4.)

Audio can use cached Qwen3-Omni AuT output, an online shared-final AuT path, or per-block online AuT depths.
Cached and shared-final paths use one adapter shared by all three blocks; the aut_layers path uses separate depth adapters.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

XATTN_AFTER = (12, 16, 20)  # 1-based encoder layers followed by a cross-attention block


class UtteranceCrossAttention(nn.Module):
    """h <- h + CA(LN(h), A | mask);  h <- h + FFN(LN(h)); rows without audio unchanged; zero-init outputs."""

    def __init__(self, d: int = 1024, heads: int = 16, ffn: int = 4096):
        super().__init__()
        self.heads = heads
        self.ln_q = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln_f = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))
        for lin in (self.o, self.ffn[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, h: torch.Tensor, A: torch.Tensor, allowed: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
        """h [B,L,d] text, A [B,F,d] audio, allowed [B,L,F] bool (T_a x V_a), row [B,L] bool (token has audio)."""
        B, L, d = h.shape
        Fn = A.shape[1]
        dh = d // self.heads
        q = self.q(self.ln_q(h)).view(B, L, self.heads, dh).transpose(1, 2)
        k = self.k(A).view(B, Fn, self.heads, dh).transpose(1, 2)
        v = self.v(A).view(B, Fn, self.heads, dh).transpose(1, 2)
        # rows with no allowed key would softmax to NaN: let them see frame 0, then zero their output
        safe = allowed.clone()
        safe[..., 0] |= ~row
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe[:, None])
        keep = row[..., None].to(h.dtype)
        h = h + self.o(out.transpose(1, 2).reshape(B, L, d)) * keep
        return h + self.ffn(self.ln_f(h)) * keep


class AccumulationHead(nn.Module):
    """Shared gated latent accumulated over all non-padding text tokens."""

    def __init__(self, d: int, n_classes: int, accum_dim: int):
        super().__init__()
        self.Wg = nn.Linear(d, accum_dim)
        self.Wv = nn.Linear(d, accum_dim)
        self.h0 = nn.Parameter(torch.zeros(accum_dim))
        self.cls = nn.Sequential(
            nn.LayerNorm(accum_dim),
            nn.Linear(accum_dim, accum_dim),
            nn.GELU(),
            nn.Linear(accum_dim, n_classes),
        )

    def latent(self, h: torch.Tensor, valid: torch.Tensor, prefix_ends: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[B, accum_dim] (whole sequence) or [B, T, accum_dim] (one readout per prefix end)."""
        gate = torch.sigmoid(self.Wg(h)) * valid[:, :, None].to(h.dtype)
        weighted_values = gate * self.Wv(h)
        if prefix_ends is None:
            return (self.h0 + weighted_values.sum(dim=1)) / (1.0 + gate.sum(dim=1))
        cumulative_values = torch.cumsum(weighted_values, dim=1)
        cumulative_gates = torch.cumsum(gate, dim=1)
        indices = prefix_ends.to(device=h.device, dtype=torch.long)[:, :, None]
        indices = indices.expand(-1, -1, self.h0.numel())
        numerator = torch.gather(cumulative_values, 1, indices)
        denominator = torch.gather(cumulative_gates, 1, indices)
        return (self.h0 + numerator) / (1.0 + denominator)

    def forward(self, h: torch.Tensor, valid: torch.Tensor, prefix_ends: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.cls(self.latent(h, valid, prefix_ends))


def add_lora(module: nn.Module, r: int, target_modules: str, dropout: float = 0.05) -> None:
    """LoRA (alpha 2r, fp32) on the target linear layers of an audio encoder; base weights stay frozen."""
    from peft import LoraConfig, inject_adapter_in_model

    inject_adapter_in_model(LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=dropout, target_modules=target_modules),
                            module)
    for n, p in module.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)


AUT_LORA_TARGETS = r"layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|fc1|fc2)"
AUT_FRONTEND = ("conv2d1", "conv2d2", "conv2d3", "conv_out")  # log-mel convolutions + their projection (14.0M)


def train_aut_frontend(aut: nn.Module) -> None:
    """Fully train the AuT convolutional front end (fp32 master weights). Narrowband log-mels spread 0–4 kHz over
    all 128 mel channels, so the pretrained frequency kernels and the channel-position projection see speech where
    they never did; LoRA on the Transformer layers cannot remap that."""
    for name in AUT_FRONTEND:
        for p in getattr(aut, name).parameters():
            p.data = p.data.float()
            p.requires_grad_(True)


W2V_TOKENS = 8192  # padded frames per w2v-BERT sub-batch (16384 left a 1.1 GiB attention recompute peak at 22+ GiB)


def gather_frames(packed: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """packed [N, d] frames, idx [B, F] packed index (-1 = padding) -> [B, F, d], padding rows zero."""
    return torch.cat([packed, packed.new_zeros(1, packed.shape[1])])[idx]


class RobertaAudioXAttnClassifier(nn.Module):
    def __init__(self, backbone_dir: str, init_ckpt: Optional[str] = None, n_classes: int = 9,
                 use_audio: bool = True, xattn_after: Sequence[int] = XATTN_AFTER, audio_dim: int = 2048,
                 max_frame_pos: int = 512, dropout: float = 0.1, scope: str = "utterance",
                 aut_layers: Optional[Sequence] = None, aut_lora: int = 0,
                 w2v_layers: Optional[Sequence[int]] = None, w2v_train_from: int = 0, xattn_checkpoint: bool = False,
                 aut_shared_final: bool = False, head_type: str = "cls", block_causal: bool = False,
                 accum_dim: int = 512, aut_input: str = "wideband", audio_aux: bool = False,
                 audio_private: bool = False, mag: bool = False, mag_after: int = 1, mag_beta: float = 0.5,
                 pretrained_backbone: bool = False, max_text_len: int = 512, mention_hazard: bool = False):
        """scope: 'utterance' — T_a attends V_a only; 'full' — every real text token (incl. [CLS], [SEP]) attends
        all audio frames of utterances 1..t. When block_causal=True, text and full-scope audio attention only
        include the current or earlier utterances.
        Audio source (block i follows RoBERTa layer xattn_after[i]):
          default — cached final AuT output [B, F, audio_dim], one adapter shared by all blocks;
          aut_shared_final — final online AuT output from one shared tower, one shared adapter for all blocks;
          aut_layers — Qwen3-Omni AuT inside the model on log-mels (bf16); block i reads AuT depth aut_layers[i]
            (encoder layer number, hidden d_model, or "out", the final projected output) through Linear + LN;
          w2v_layers — w2v-BERT 2.0 inside the model on fbanks (bf16 autocast); block i reads the output of
            w2v-BERT layer w2v_layers[i] (hidden 1024 = RoBERTa hidden) through a LayerNorm.
        aut_lora: LoRA rank on the AuT encoder layers (0 = frozen).
        aut_input: 'wideband' (16 kHz Whisper log-mels, the AuT's own input) or 'narrowband' (0–4 kHz log-mels of the
          8 kHz telephone signal, see audio_cache.feature_extractor); narrowband also trains the AuT front end.
        w2v_train_from: first trainable w2v-BERT Conformer layer (0 = all frozen). w2v-BERT 2.0 follows the
          w2v-BERT XL layout: layers 1-12 are the contrastive (w2v) module, 13-24 the masked-prediction (BERT) one.
        xattn_checkpoint: recompute adapters + cross-attention blocks in backward (for many blocks / long audio).
        audio_aux / audio_private / mag: the extra audio paths of models/roberta_xattn/fusion.py (accum head and the
          online shared-final AuT only): an audio-only auxiliary head on the cross-attention memory, an
          audio-specific late-fusion head on the raw AuT frames, and a MAG shift after encoder layer mag_after."""
        super().__init__()
        if head_type not in ("cls", "accum"):
            raise ValueError(f"unsupported head_type {head_type!r}")
        self.head_type = head_type
        self.block_causal = bool(block_causal)
        if max_text_len < 1:
            raise ValueError("max_text_len must include CLS and be positive")
        if mention_hazard and head_type != "accum":
            raise ValueError("mention_hazard requires the accumulation head")
        self.max_text_len = max_text_len
        self.mention_hazard = bool(mention_hazard)
        if pretrained_backbone and init_ckpt:
            raise ValueError("public encoder initialization cannot also load a classifier checkpoint")
        self.enc = (AutoModel.from_pretrained(backbone_dir) if pretrained_backbone else
                    AutoModel.from_config(AutoConfig.from_pretrained(backbone_dir)))
        self.drop = nn.Dropout(dropout)
        d = self.enc.config.hidden_size
        self.head = nn.Linear(d, n_classes) if head_type == "cls" else AccumulationHead(d, n_classes, accum_dim)
        if init_ckpt:
            ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
            state = {k: v.float() for k, v in ck["state"].items()}
            if head_type == "accum":
                state = {k: v for k, v in state.items() if not k.startswith("head.")}
            self.load_state_dict(state, strict=False)
        self._grow_text_positions(max_text_len)
        if self.mention_hazard:
            self.hazard_head = nn.Linear(accum_dim, 37)
        assert scope in ("utterance", "full"), scope
        assert not (aut_layers and w2v_layers), "one audio encoder"
        assert not (aut_shared_final and (aut_layers or w2v_layers)), "shared-final AuT cannot be combined with encoder layers"
        self.use_audio, self.scope, self.xattn_checkpoint = use_audio, scope, xattn_checkpoint
        self.aut_shared_final = bool(use_audio and aut_shared_final)
        self.aut_layers = tuple(aut_layers) if use_audio and aut_layers else None
        self.w2v_layers = tuple(w2v_layers) if use_audio and w2v_layers else None
        if aut_input not in ("wideband", "narrowband"):
            raise ValueError(f"unknown aut_input {aut_input!r}")
        narrowband = aut_input == "narrowband"
        if narrowband and not (self.aut_shared_final or self.aut_layers):
            raise ValueError("narrowband input needs the AuT inside the model (aut_shared_final or aut_layers)")
        self.audio_trainable = bool((self.aut_shared_final and (aut_lora or narrowband))
                                    or (self.aut_layers and (aut_lora or narrowband))
                                    or (self.w2v_layers and w2v_train_from))
        self._unimodal_requested = False
        self._unimodal_hidden = None
        self._ctx = None
        if use_audio:
            if self.aut_shared_final:
                from dataset_frame.audio_cache import load_audio_tower

                self.aut = load_audio_tower("cpu", torch.bfloat16)
                if aut_lora:
                    add_lora(self.aut, aut_lora, AUT_LORA_TARGETS)
                    self.aut.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if narrowband:
                    train_aut_frontend(self.aut)
                self.adapter = nn.Sequential(nn.Linear(self.aut.config.output_dim, d), nn.LayerNorm(d))
            elif self.aut_layers:
                from dataset_frame.audio_cache import load_audio_tower

                assert len(self.aut_layers) == len(xattn_after), (self.aut_layers, xattn_after)
                self.aut = load_audio_tower("cpu", torch.bfloat16)
                if aut_lora:
                    add_lora(self.aut, aut_lora, AUT_LORA_TARGETS)
                    # non-reentrant: the hidden states taken from layers 16/24 by forward hooks keep their graph
                    self.aut.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if narrowband:
                    train_aut_frontend(self.aut)
                dims = [self.aut.config.output_dim if l == "out" else self.aut.config.d_model for l in self.aut_layers]
                self.adapters = nn.ModuleList(nn.Sequential(nn.Linear(k, d), nn.LayerNorm(d)) for k in dims)
            elif self.w2v_layers:
                from transformers import Wav2Vec2BertModel

                from dataset_frame.prefix_dataset import W2VBERT_REPO

                assert len(self.w2v_layers) == len(xattn_after), (self.w2v_layers, xattn_after)
                # layerdrop off: block i must always see layer w2v_layers[i]; SpecAugment is off in the config.
                # FP32 master weights, BF16 compute (autocast). In BF16 w2v-BERT hidden states differ from FP32 by
                # up to ~16% (relative L2, layer 12) and depend on the sub-batch composition.
                self.w2v = Wav2Vec2BertModel.from_pretrained(W2VBERT_REPO, dtype=torch.float32, layerdrop=0.0)
                self.w2v.requires_grad_(False)
                assert self.w2v.config.hidden_size == d and not self.w2v.config.apply_spec_augment
                if w2v_train_from:
                    for layer in self.w2v.encoder.layers[w2v_train_from - 1:]:
                        layer.requires_grad_(True)
                    # frozen lower layers build no graph; trainable upper layers are recomputed in backward
                    self.w2v.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                self.adapters = nn.ModuleList(nn.LayerNorm(d) for _ in self.w2v_layers)
                self.w2v_train_from = w2v_train_from
            else:
                self.adapter = nn.Sequential(nn.Linear(audio_dim, d), nn.LayerNorm(d))
            self.frame_pos = nn.Embedding(max_frame_pos, d)
            nn.init.zeros_(self.frame_pos.weight)
            self.xattn = nn.ModuleList(UtteranceCrossAttention(d, self.enc.config.num_attention_heads,
                                                               self.enc.config.intermediate_size)
                                       for _ in xattn_after)
            for i, (block, layer_no) in enumerate(zip(self.xattn, xattn_after)):
                self.enc.encoder.layer[layer_no - 1].register_forward_hook(self._make_hook(block, i))
        self.audio_aux, self.audio_private, self.mag = bool(audio_aux), bool(audio_private), bool(mag)
        self._mag_ctx = None
        if self.audio_aux or self.audio_private or self.mag:
            if not (self.aut_shared_final and head_type == "accum"):
                raise ValueError("audio_aux/audio_private/mag need aut_shared_final and the accum head")
            from models.roberta_xattn.fusion import MultimodalAdaptationGate

            if self.audio_aux:
                self.audio_aux_head = AccumulationHead(d, n_classes, accum_dim)
            if self.audio_private:
                self.private_proj = nn.Sequential(nn.Linear(self.aut.config.output_dim, d), nn.LayerNorm(d))
                self.private_head = AccumulationHead(d, n_classes, accum_dim)
            if self.mag:
                self.mag_gate = MultimodalAdaptationGate(d, 2 * self.aut.config.num_mel_bins, mag_beta, dropout)
                self.enc.encoder.layer[mag_after - 1].register_forward_hook(self._mag_hook)

    FRESH_PREFIXES = ("head.", "audio_aux_head.", "private_proj.", "private_head.", "mag_gate.", "hazard_head.")

    @property
    def has_aux(self) -> bool:
        return self.audio_aux or self.audio_private or self.mention_hazard

    def fresh_modules(self) -> list:
        """Modules trained from scratch at the head learning rate (accum head and the extra audio paths)."""
        names = ("head", "audio_aux_head", "private_proj", "private_head", "mag_gate", "hazard_head")
        return [getattr(self, n) for n in names if hasattr(self, n)]

    def _mag_hook(self, module, args, output):
        if self._mag_ctx is None:
            return output
        a, has = self._mag_ctx
        return (self.mag_gate(output[0], a, has),) + tuple(output[1:])

    def _block(self, i, h, src, audio_idx, pos, allowed, row):
        """Audio memory of block i (adapter of encoder frames, or the shared cached-audio memory) + block i."""
        if audio_idx is None:
            A = src
        else:
            ad = self.adapters[i]
            A = ad(gather_frames(src, audio_idx).to(next(ad.parameters()).dtype)) + pos
        dt = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else A.dtype
        return self.xattn[i](h, A.to(dt), allowed, row)

    def _make_hook(self, block, i):
        def hook(module, args, output):
            if self._unimodal_requested and i == 0:
                self._unimodal_hidden = output[0]
            if self._ctx is None:
                return output
            srcs, audio_idx, pos, allowed, row = self._ctx
            args_ = (i, output[0], srcs[i], audio_idx, pos, allowed, row)
            if self.xattn_checkpoint and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                h = checkpoint(self._block, *args_, use_reentrant=False)
            else:
                h = self._block(*args_)
            return (h,) + tuple(output[1:])
        return hook

    def train(self, mode: bool = True):
        """Frozen w2v-BERT parts (feature projection, layers below w2v_train_from) stay in eval mode: no conv dropout
        on features nobody trains."""
        super().train(mode)
        if getattr(self, "w2v", None) is not None:
            n_frozen = self.w2v_train_from - 1 if self.w2v_train_from else len(self.w2v.encoder.layers)
            self.w2v.feature_projection.eval()
            for layer in self.w2v.encoder.layers[:n_frozen]:
                layer.eval()
        return self

    @property
    def hidden_size(self) -> int:
        return self.enc.config.hidden_size

    def new_parameters(self):
        """Trainable parameters that are not pretrained (adapters, position embedding, cross-attention blocks,
        audio-encoder LoRA). Trainable pretrained audio-encoder layers are not included."""
        if not self.use_audio:
            return []
        return [p for n, p in self.named_parameters()
                if p.requires_grad and (n.startswith(("adapter.", "adapters.", "frame_pos.", "xattn.")) or "lora_" in n)]

    def _frozen_encoder_keys(self) -> set:
        return {n for n, p in self.named_parameters() if n.startswith(("aut.", "w2v.")) and not p.requires_grad}

    def checkpoint_state(self) -> dict:
        """state_dict without the frozen audio-encoder weights (they are reloaded from their public checkpoints)."""
        frozen = self._frozen_encoder_keys()
        return {k: v for k, v in self.state_dict().items() if k not in frozen}

    def _grow_text_positions(self, max_text_len: int) -> None:
        """Tile learned non-special positions; never change or truncate an existing row or the audio table."""
        emb = self.enc.embeddings
        old = emb.position_embeddings
        offset = old.padding_idx
        if offset is None:
            offset = self.enc.config.pad_token_id
        offset = 0 if offset is None else offset
        rows = max_text_len + offset + 1
        if rows <= old.num_embeddings:
            return
        start = offset + 1
        if old.num_embeddings <= start:
            raise ValueError("position table has no learned non-special positions to tile")
        grown = nn.Embedding(rows, old.embedding_dim, padding_idx=old.padding_idx,
                             device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            grown.weight[:old.num_embeddings].copy_(old.weight)
            indices = torch.arange(rows - old.num_embeddings, device=old.weight.device)
            indices = indices.remainder(old.num_embeddings - start) + start
            grown.weight[old.num_embeddings:].copy_(old.weight[indices])
        grown.weight.requires_grad_(old.weight.requires_grad)
        emb.position_embeddings = grown
        self.enc.config.max_position_embeddings = rows
        emb.register_buffer("position_ids", torch.arange(rows, device=old.weight.device).expand(1, -1),
                            persistent=False)
        emb.register_buffer("token_type_ids", torch.zeros((1, rows), device=old.weight.device, dtype=torch.long),
                            persistent=False)

    def load_checkpoint_state(self, state: dict, load_head: bool = True,
                              allow_missing_hazard: bool = False) -> None:
        load_state = dict(state) if load_head else {k: v for k, v in state.items() if not k.startswith("head.")}
        key = "enc.embeddings.position_embeddings.weight"
        if key in load_state:
            source = load_state[key]
            target = self.enc.embeddings.position_embeddings
            offset = target.padding_idx
            if offset is None:
                offset = self.enc.config.pad_token_id
            start = (0 if offset is None else offset) + 1
            if source.shape[0] > target.num_embeddings:
                self._grow_text_positions(source.shape[0] - start)
                target = self.enc.embeddings.position_embeddings
            if source.shape[0] < target.num_embeddings:
                if source.shape[0] <= start:
                    raise ValueError("checkpoint has no learned non-special text positions")
                indices = torch.arange(target.num_embeddings - source.shape[0], device=source.device)
                indices = indices.remainder(source.shape[0] - start) + start
                load_state[key] = torch.cat((source, source[indices]), dim=0)
        missing, unexpected = self.load_state_dict(load_state, strict=False)
        missing = set(missing) - self._frozen_encoder_keys()
        if allow_missing_hazard and self.mention_hazard:
            missing = {k for k in missing if not k.startswith("hazard_head.")}
        if not load_head:
            # transfer from pretraining: the head and the extra audio paths start fresh
            missing = {k for k in missing if not k.startswith(self.FRESH_PREFIXES)}
            unexpected = [k for k in unexpected if not k.startswith("head.")]
        if missing or unexpected:
            raise KeyError(f"checkpoint mismatch: missing {sorted(missing)[:3]}, unexpected {unexpected[:3]}")

    @torch.no_grad()
    def branch_norms(self):
        """Frobenius norms of the zero-initialised output layers: how much each block writes into the text."""
        if not self.use_audio:
            return {}
        return {f"xattn{i}": (round(float(b.o.weight.norm()), 4), round(float(b.ffn[-1].weight.norm()), 4))
                for i, b in enumerate(self.xattn)}

    def encode_audio(self, feats: torch.Tensor, feat_lens: torch.Tensor) -> list:
        """In-model audio encoder: inputs [sum T, D] of several utterances (concatenated in order, feat_lens [n]) ->
        for every block the packed frames [sum frames, dim] of its encoder depth. Utterances never see each other."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.audio_trainable):
            if self.aut_shared_final:
                from models.qwen3_omni_cls.model import run_audio_tower_layers

                x = feats.T if feats.numel() else feats.new_zeros(self.aut.config.num_mel_bins, 0)
                out = run_audio_tower_layers(self.aut, x.to(self.aut.conv_out.weight.dtype), feat_lens, ("out",))
                if self.mag:
                    from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import \
                        _get_feat_extract_output_lengths

                    from models.roberta_xattn.fusion import utterance_logmel_stats

                    counts = _get_feat_extract_output_lengths(feat_lens).to(out[0].device)
                    frame_utt = torch.repeat_interleave(torch.arange(len(counts), device=out[0].device), counts)
                    out = out + [utterance_logmel_stats(feats, feat_lens), frame_utt]
                return out
            if self.aut_layers:
                from models.qwen3_omni_cls.model import run_audio_tower_layers

                x = feats.T if feats.numel() else feats.new_zeros(self.aut.config.num_mel_bins, 0)
                return run_audio_tower_layers(self.aut, x.to(self.aut.conv_out.weight.dtype), feat_lens,
                                              self.aut_layers)
            return self._encode_w2v(feats, feat_lens)

    def _encode_w2v(self, feats: torch.Tensor, feat_lens: torch.Tensor) -> list:
        """Each utterance is its own padded row (attention and the causal depthwise conv are masked), in
        length-sorted sub-batches of at most W2V_TOKENS padded frames."""
        lens = feat_lens.tolist()
        d = self.w2v.config.hidden_size
        if not lens:
            return [feats.new_zeros(0, d, dtype=torch.bfloat16) for _ in self.w2v_layers]
        parts = torch.split(feats.float(), lens)
        order = sorted(range(len(lens)), key=lambda j: -lens[j])
        out = [[None] * len(lens) for _ in self.w2v_layers]
        s = 0
        while s < len(order):
            T = lens[order[s]]
            chunk = order[s: s + max(1, W2V_TOKENS // T)]
            s += len(chunk)
            x = nn.utils.rnn.pad_sequence([parts[j] for j in chunk], batch_first=True)
            mask = (torch.arange(T, device=x.device)[None] < feat_lens[chunk].to(x.device)[:, None]).long()
            hs = self.w2v(input_features=x, attention_mask=mask, output_hidden_states=True).hidden_states
            for li, l in enumerate(self.w2v_layers):
                for r, j in enumerate(chunk):
                    out[li][j] = hs[l][r, : lens[j]]
        # BF16 frames: halves the memory of 24 layers of frames
        return [torch.cat(o).to(torch.bfloat16) for o in out]

    def forward(self, input_ids, attention_mask, text_utt=None, audio=None, audio_utt=None, audio_pos=None,
                feats=None, feat_lens=None, audio_idx=None, enc_feats=None, return_hidden: bool = False,
                return_unimodal: bool = False, prefix_ends: Optional[torch.Tensor] = None, return_aux: bool = False):
        """Cached audio: audio [B, F, audio_dim]. In-model encoder: feats/feat_lens (or enc_feats, precomputed
        encode_audio output) plus audio_idx [B, F], the packed frame index of each audio slot (-1 = padding).
        return_unimodal returns (final hidden, text hidden immediately before the first cross-attention block).
        return_aux returns (logits, dict of the extra audio paths' outputs) for their training losses."""
        if return_hidden and return_unimodal:
            raise ValueError("return_hidden and return_unimodal are mutually exclusive")
        if return_unimodal and (not self.use_audio or not self.xattn):
            raise ValueError("return_unimodal requires at least one audio cross-attention block")
        if self.block_causal and text_utt is None:
            raise ValueError("block_causal requires text_utt")
        if prefix_ends is not None and self.head_type != "accum":
            raise ValueError("prefix_ends are supported only by the accum head")
        self._unimodal_hidden = None
        self._unimodal_requested = return_unimodal
        try:
            memory = raw = audio_valid = None
            if self.use_audio:
                pos = self.frame_pos(audio_pos)
                if self.aut_shared_final or self.aut_layers or self.w2v_layers:
                    srcs = enc_feats if enc_feats is not None else self.encode_audio(feats, feat_lens)
                    if self.aut_shared_final:
                        if audio_idx is None:
                            raise ValueError("aut_shared_final requires packed-frame audio_idx")
                        raw = gather_frames(srcs[0], audio_idx)
                        audio_valid = audio_idx >= 0
                        if self.mag:
                            from models.roberta_xattn.fusion import token_utterance_features

                            self._mag_ctx = token_utterance_features(srcs[1], srcs[2], audio_idx, audio_utt,
                                                                     text_utt)
                        memory = self.adapter(raw.to(self.adapter[0].weight.dtype)) + pos
                        srcs = [memory] * len(self.xattn)
                        audio_idx = None
                else:
                    audio_idx = None
                    srcs = [self.adapter(audio.to(self.adapter[0].weight.dtype)) + pos] * len(self.xattn)
                if self.scope == "utterance":
                    allowed = (text_utt[:, :, None] == audio_utt[:, None, :]) & (text_utt[:, :, None] > 0)
                    if self.block_causal:
                        allowed &= attention_mask[:, :, None] > 0
                elif self.block_causal:
                    text_keys = text_utt[:, :, None]
                    audio_keys = audio_utt[:, None, :]
                    allowed = ((audio_keys <= text_keys) & (audio_keys > 0) & (text_keys > 0)
                               & (attention_mask[:, :, None] > 0))
                else:
                    allowed = (attention_mask[:, :, None] > 0) & (audio_utt[:, None, :] > 0)
                self._ctx = (srcs, audio_idx, pos, allowed, allowed.any(-1))
            encoder_attention_mask = attention_mask
            if self.block_causal:
                # HF RobertaModel accepts a 3-D binary mask and expands it to an additive
                # [batch, heads, query, key] mask inside the encoder, preserving layer hooks.
                valid_keys = attention_mask[:, None, :] > 0
                causal_blocks = text_utt[:, None, :] <= text_utt[:, :, None]
                encoder_attention_mask = (valid_keys & causal_blocks).long()
            h = self.enc(input_ids=input_ids, attention_mask=encoder_attention_mask).last_hidden_state
            if return_unimodal:
                if self._unimodal_hidden is None:
                    raise RuntimeError("first cross-attention hook did not capture unimodal text")
                return h, self._unimodal_hidden
            if return_hidden:
                return h
            if self.head_type != "accum":
                return self.head(self.drop(h[:, 0].float()))
            z_text = self.head.latent(self.drop(h.float()), attention_mask > 0, prefix_ends=prefix_ends)
            logits = self.head.cls(z_text)
            aux = {}
            if self.mention_hazard and return_aux:
                aux["hazard_logits"] = self.hazard_head(z_text)
            if self.audio_aux or self.audio_private:
                from models.roberta_xattn.fusion import audio_readout

                n_prefixes = None if prefix_ends is None else prefix_ends.shape[1]
                if self.audio_aux:
                    aux["audio_logits"] = audio_readout(self.audio_aux_head, self.drop(memory.float()), audio_valid,
                                                        audio_utt, n_prefixes)[0]
                if self.audio_private:
                    private = self.private_proj(raw.to(self.private_proj[0].weight.dtype))
                    private_logits, z_audio = audio_readout(self.private_head, self.drop(private.float()),
                                                            audio_valid, audio_utt, n_prefixes)
                    aux.update(text_logits=logits, private_logits=private_logits, z_text=z_text, z_audio=z_audio)
                    logits = logits + private_logits
            return (logits, aux) if return_aux else logits
        finally:
            self._ctx = None
            self._mag_ctx = None
            self._unimodal_requested = False
            self._unimodal_hidden = None
