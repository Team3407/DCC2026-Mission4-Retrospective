"""Qwen3-Omni audio tower (AuT) used by the RoBERTa member: offline loading and batch-independent forward.

The weights are the public thinker.audio_tower tensors of Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f7, extracted to
assets/aut/audio_tower.safetensors (see asset_manifest.json); the learned AuT LoRA comes from the RoBERTa checkpoint.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import _get_feat_extract_output_lengths


def load_aut(asset_dir: str | Path, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Frozen AuT built from the Omni config and the extracted tower weights (strict load)."""
    cfg = AutoConfig.from_pretrained(asset_dir, local_files_only=True).thinker_config.audio_config
    cfg._attn_implementation = "sdpa"
    tower = Qwen3OmniMoeAudioEncoder._from_config(cfg, dtype=dtype)
    tower.load_state_dict(load_file(str(Path(asset_dir) / "audio_tower.safetensors")), strict=True)
    return window_audio_attention(tower.requires_grad_(False).eval())


def window_audio_attention(tower: nn.Module) -> nn.Module:
    """Keep every AuT attention window independent under sdpa.

    transformers 4.57.3 calls each layer as layer(hidden, cu_seqlens) and only flash attention honours cu_seqlens, so
    the block-diagonal window mask the class defines (_prepare_attention_mask) is passed to every layer. transformers
    5 splits the windows itself in the non-flash path (no _prepare_attention_mask), so nothing is added there.
    """
    if not hasattr(tower, "_prepare_attention_mask"):
        return tower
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


def run_audio_tower_layers(tower: nn.Module, x: torch.Tensor, lens: torch.Tensor, layers) -> list:
    """AuT forward that does not depend on what else is in the batch, returning several depths.

    x: [128, sum T] log-mels of several audios concatenated; lens: [n] mel lengths. layers: 1-based encoder layer
    numbers or "out" (final projected output, [sum frames, output_dim]). Each 100-frame chunk is padded to the
    longest chunk of the batch and padding becomes GELU(bias) in the first conv, so a zero 1 s dummy audio is appended
    to pad every chunk to 100 frames; its output frames are dropped (training used the same rule).
    """
    chunk = 2 * tower.n_window
    dummy = torch.zeros(x.shape[0], chunk, dtype=x.dtype, device=x.device)
    caught = {}
    hooks = [tower.layers[l - 1].register_forward_hook(
        lambda m, a, o, l=l: caught.__setitem__(l, o[0] if isinstance(o, tuple) else o))
        for l in layers if l != "out"]
    try:
        out = tower(torch.cat([x, dummy], 1),
                    feature_lens=torch.cat([lens, lens.new_tensor([chunk])])).last_hidden_state
    finally:
        for h in hooks:
            h.remove()
    n = out.shape[0] - int(_get_feat_extract_output_lengths(torch.tensor(chunk)))
    return [(out if l == "out" else caught[l])[:n] for l in layers]
