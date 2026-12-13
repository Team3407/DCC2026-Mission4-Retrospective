"""Shared, target-free waveform preparation and frozen WavLM pooling helpers."""

from __future__ import annotations

import os
import math
from typing import Any, Sequence

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

from src.ssl_compare import MAX_SECONDS, SAMPLE_RATE, SSL_SAMPLE_RATE, linear_upsample_8k_to_16k


WAVLM_MODEL_NAME = "microsoft/wavlm-base-plus"
WAVLM_SV_MODEL_NAME = "microsoft/wavlm-base-plus-sv"
# WavLMForXVector's convolutional and TDNN stacks need more than the former
# 4,000-sample floor. 6,000 samples is the measured boundary; keep 0.5 s of
# 16 kHz input as a conservative, target-independent safety margin.
MIN_XVECTOR_SAMPLES = 8_000


def resolve_device(requested: str) -> str:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested, but MPS is unavailable")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare_ssl_batch(
    waveforms_8k: Sequence[np.ndarray],
    feature_extractor: Any,
    device: str,
    *,
    max_seconds: float = MAX_SECONDS,
    minimum_samples: int = 1,
    independent_normalization: bool = False,
    fixed_samples_8k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce P1 normalization and return inputs plus the true-length mask.

    ``fixed_samples_8k`` fixes the tensor width seen by the accelerator while
    preserving the original batch-width normalization. This makes the result
    numerically compatible with the P1-A cache and limits MPS to a small,
    deterministic set of allocation shapes.
    """
    if not waveforms_8k:
        raise ValueError("SSL batch must not be empty")
    if math.isfinite(max_seconds):
        converted = [linear_upsample_8k_to_16k(item, max_seconds=max_seconds) for item in waveforms_8k]
    else:
        converted = []
        for item in waveforms_8k:
            signal = np.asarray(item, dtype=np.float32).reshape(-1)
            if signal.size == 0:
                signal = np.zeros(1, dtype=np.float32)
            positions = np.linspace(0, signal.size - 1, signal.size * 2)
            converted.append(np.interp(positions, np.arange(signal.size), signal).astype(np.float32))
    if independent_normalization:
        if fixed_samples_8k is not None:
            raise ValueError("fixed_samples_8k is unsupported with independent_normalization")
        adjusted = [
            np.pad(item, (0, max(0, minimum_samples - len(item))))
            if len(item) < minimum_samples
            else item
            for item in converted
        ]
        encoded = feature_extractor(
            adjusted,
            sampling_rate=SSL_SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        input_values = encoded["input_values"]
        attention_mask = encoded["attention_mask"]
        if input_values.shape[1] < MIN_XVECTOR_SAMPLES:
            # Keep the physical tensor TDNN-safe even when a caller explicitly
            # requests the legacy 4,000-sample M1 mask. This tail is batch
            # padding and therefore remains zero in the attention mask.
            extra = MIN_XVECTOR_SAMPLES - input_values.shape[1]
            input_values = torch.nn.functional.pad(input_values, (0, extra))
            attention_mask = torch.nn.functional.pad(attention_mask, (0, extra))
        return input_values.to(device), attention_mask.to(device)

    width = max(minimum_samples, max(len(item) for item in converted))
    padded = np.zeros((len(converted), width), dtype=np.float32)
    attention = np.zeros((len(converted), width), dtype=np.int64)
    for row, item in enumerate(converted):
        length = max(len(item), minimum_samples)
        padded[row, : len(item)] = item
        # X-vector TDNN layers require about 0.2 s. Fixed right-zero padding is
        # marked as valid only when necessary to make very short spans legal.
        attention[row, :length] = 1
    encoded = feature_extractor(
        list(padded),
        sampling_rate=SSL_SAMPLE_RATE,
        return_tensors="pt",
        # Rows already share the legacy batch width. Do not ask the processor
        # to choose another dynamic padding shape.
        padding=False,
    )
    input_values = encoded["input_values"]
    if fixed_samples_8k is not None:
        if fixed_samples_8k < 1:
            raise ValueError("fixed_samples_8k must be positive")
        fixed_width = fixed_samples_8k * (SSL_SAMPLE_RATE // SAMPLE_RATE)
        if input_values.shape[1] > fixed_width:
            raise ValueError(
                f"fixed SSL width {fixed_width} is below batch width {input_values.shape[1]}"
            )
        extra = fixed_width - input_values.shape[1]
        if extra:
            # The old P1-A path normalized after zero-padding to the batch
            # maximum. Extend that already-normalized zero tail without
            # changing its statistics, rather than renormalizing at the fixed
            # bucket width.
            means = padded.mean(axis=1, dtype=np.float32)
            variances = padded.var(axis=1, dtype=np.float32)
            normalized_zero = -means / np.sqrt(variances + np.float32(1e-7))
            tail = torch.from_numpy(normalized_zero).unsqueeze(1).expand(-1, extra)
            input_values = torch.cat((input_values, tail), dim=1)
            attention = np.pad(attention, ((0, 0), (0, extra)))
    return input_values.to(device), torch.as_tensor(attention, device=device)


def pool_hidden_state_batch(
    model: Any,
    feature_extractor: Any,
    waveforms_8k: Sequence[np.ndarray],
    device: str,
    layer: int,
    *,
    fixed_samples_8k: int | None = None,
) -> np.ndarray:
    """Return mean+std WavLM hidden states; no target can enter this API."""
    input_values, attention_mask = prepare_ssl_batch(
        waveforms_8k,
        feature_extractor,
        device,
        fixed_samples_8k=fixed_samples_8k,
    )
    with torch.inference_mode():
        if fixed_samples_8k is None:
            result = model(
                input_values,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            if result.hidden_states is None or layer >= len(result.hidden_states):
                raise RuntimeError(
                    f"WavLM returned {len(result.hidden_states or ())} hidden states; layer {layer} missing"
                )
            selected_hidden = result.hidden_states[layer]
        else:
            selected_hidden = _fixed_padding_wavlm_hidden_state(
                model, input_values, attention_mask, layer
            )
    hidden = selected_hidden.detach().float().cpu().numpy()
    frame_lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1)).cpu().numpy()
    pooled = np.empty((len(waveforms_8k), hidden.shape[-1] * 2), dtype=np.float32)
    for row, frame_length in enumerate(frame_lengths):
        frames = hidden[row, : max(1, int(frame_length))]
        pooled[row] = np.concatenate((frames.mean(axis=0), frames.std(axis=0)))
    if not np.all(np.isfinite(pooled)):
        raise RuntimeError("non-finite WavLM pooled feature")
    return pooled


def _trimmed_mean_hidden(frames: np.ndarray, fraction: float) -> np.ndarray:
    """Pool hidden frames after symmetric per-channel temporal trimming."""
    values = np.asarray(frames, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("hidden frames must be a non-empty 2-D array")
    if not 0.0 <= fraction < 0.5:
        raise ValueError("trim fraction must be in [0, 0.5)")
    frame_count = values.shape[0]
    trim = int(np.floor(frame_count * fraction))
    if frame_count - 2 * trim < 1:
        trim = max(0, (frame_count - 1) // 2)
    ordered = np.sort(values, axis=0)
    return ordered[trim : frame_count - trim].mean(axis=0, dtype=np.float64).astype(np.float32)


def pool_hidden_state_batch_trimmed(
    model: Any,
    feature_extractor: Any,
    waveforms_8k: Sequence[np.ndarray],
    device: str,
    layer: int,
    *,
    fixed_samples_8k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return trim10 and trim20 pools from exactly one WavLM forward pass."""
    input_values, attention_mask = prepare_ssl_batch(
        waveforms_8k,
        feature_extractor,
        device,
        fixed_samples_8k=fixed_samples_8k,
    )
    with torch.inference_mode():
        if fixed_samples_8k is None:
            result = model(
                input_values,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            if result.hidden_states is None or layer >= len(result.hidden_states):
                raise RuntimeError(
                    f"WavLM returned {len(result.hidden_states or ())} hidden states; layer {layer} missing"
                )
            selected_hidden = result.hidden_states[layer]
        else:
            selected_hidden = _fixed_padding_wavlm_hidden_state(
                model, input_values, attention_mask, layer
            )
    hidden = selected_hidden.detach().float().cpu().numpy()
    frame_lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1)).cpu().numpy()
    trim10 = np.empty((len(waveforms_8k), hidden.shape[-1]), dtype=np.float32)
    trim20 = np.empty_like(trim10)
    for row, frame_length in enumerate(frame_lengths):
        frames = hidden[row, : max(1, int(frame_length))]
        trim10[row] = _trimmed_mean_hidden(frames, 0.10)
        trim20[row] = _trimmed_mean_hidden(frames, 0.20)
    if not np.all(np.isfinite(trim10)) or not np.all(np.isfinite(trim20)):
        raise RuntimeError("non-finite trimmed WavLM pooled feature")
    return trim10, trim20


def _fixed_padding_wavlm_hidden_state(
    model: Any,
    input_values: torch.Tensor,
    attention_mask: torch.Tensor,
    layer: int,
) -> torch.Tensor:
    """Run WavLM at fixed shapes while preserving legacy GroupNorm semantics.

    WavLM Base+ uses temporal GroupNorm after its first convolution. Merely
    appending masked padding therefore changes every valid frame. Compute that
    normalization over the legacy batch-width prefix, but keep all accelerator
    tensors at the fixed bucket width. Subsequent padding is zero-masked before
    the encoder, so the selected valid frames remain P1-A compatible.
    """
    conv_layers = model.feature_extractor.conv_layers
    if not conv_layers:
        raise RuntimeError("WavLM feature extractor has no convolution layers")
    first = conv_layers[0]
    norm = first.layer_norm
    if not isinstance(norm, torch.nn.GroupNorm) or norm.num_groups != norm.num_channels:
        raise RuntimeError("fixed padding requires WavLM's per-channel first-layer GroupNorm")

    hidden_states = first.conv(input_values[:, None])
    legacy_input_width = int(attention_mask.sum(-1).max().item())
    kernel = int(first.conv.kernel_size[0])
    stride = int(first.conv.stride[0])
    padding = int(first.conv.padding[0])
    dilation = int(first.conv.dilation[0])
    legacy_conv_width = (
        (legacy_input_width + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
    )
    if not 0 < legacy_conv_width <= hidden_states.shape[-1]:
        raise RuntimeError(
            f"invalid legacy convolution width {legacy_conv_width}/{hidden_states.shape[-1]}"
        )

    # Fixed-width masked moments avoid presenting the MPS allocator with a new
    # reduction shape for every batch maximum.
    prefix_mask = (
        torch.arange(hidden_states.shape[-1], device=hidden_states.device) < legacy_conv_width
    ).to(hidden_states.dtype)[None, None, :]
    mean = (hidden_states * prefix_mask).sum(dim=-1, keepdim=True) / legacy_conv_width
    variance = (
        (hidden_states - mean).square() * prefix_mask
    ).sum(dim=-1, keepdim=True) / legacy_conv_width
    hidden_states = (hidden_states - mean) * torch.rsqrt(variance + norm.eps)
    if norm.affine:
        hidden_states = (
            hidden_states * norm.weight[None, :, None] + norm.bias[None, :, None]
        )
    hidden_states = first.activation(hidden_states)
    for conv_layer in conv_layers[1:]:
        hidden_states = conv_layer(hidden_states)

    extract_features = hidden_states.transpose(1, 2)
    feature_attention_mask = model._get_feature_vector_attention_mask(
        extract_features.shape[1], attention_mask, add_adapter=False
    )
    hidden_states, _ = model.feature_projection(extract_features)
    hidden_states = model._mask_hidden_states(
        hidden_states, mask_time_indices=None, attention_mask=feature_attention_mask
    )
    encoder_outputs = model.encoder(
        hidden_states,
        attention_mask=feature_attention_mask,
        output_attentions=False,
        output_hidden_states=True,
        return_dict=True,
    )
    if encoder_outputs.hidden_states is None or layer >= len(encoder_outputs.hidden_states):
        raise RuntimeError(
            f"WavLM returned {len(encoder_outputs.hidden_states or ())} hidden states; "
            f"layer {layer} missing"
        )
    return encoder_outputs.hidden_states[layer]


def xvector_batch(
    model: Any,
    feature_extractor: Any,
    waveforms_8k: Sequence[np.ndarray],
    device: str,
    *,
    minimum_samples: int = MIN_XVECTOR_SAMPLES,
) -> np.ndarray:
    """Return one 512-D WavLM speaker embedding per caller-only waveform."""
    input_values, attention_mask = prepare_ssl_batch(
        waveforms_8k,
        feature_extractor,
        device,
        max_seconds=float("inf"),
        minimum_samples=minimum_samples,
        independent_normalization=True,
    )
    with torch.inference_mode():
        embeddings = model(
            input_values,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        ).embeddings
    result = embeddings.detach().float().cpu().numpy().astype(np.float32, copy=False)
    if result.ndim != 2 or result.shape[1] != 512 or not np.all(np.isfinite(result)):
        raise RuntimeError(f"invalid WavLM x-vector batch: shape={result.shape}")
    return result


def pool_hidden_state_batch_masked(
    model: Any,
    feature_extractor: Any,
    waveforms_8k: Sequence[np.ndarray],
    device: str,
    layer: int,
    *,
    fixed_samples_8k: int | None = None,
    minimum_samples: int = 400,
) -> np.ndarray:
    """Mean+population-std pooling driven by the attention mask.

    ``_fixed_padding_wavlm_hidden_state`` exists because WavLM Base+ applies a
    temporal GroupNorm after its first convolution, so padding leaks into every
    valid frame. WavLM Large uses ``feat_extract_norm="layer"`` instead, which is
    per-frame, so zero padding cannot reach the valid frames and the plain
    forward pass is already bucket-safe. This helper reproduces exactly what
    ``src/extract_large_l2.py`` computed for the cached features, so the head
    sees the same values at inference time.
    """
    input_values, attention_mask = prepare_ssl_batch(
        waveforms_8k,
        feature_extractor,
        device,
        minimum_samples=minimum_samples,
        fixed_samples_8k=fixed_samples_8k,
    )
    with torch.inference_mode():
        result = model(
            input_values,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        if result.hidden_states is None or layer >= len(result.hidden_states):
            raise RuntimeError(
                f"WavLM returned {len(result.hidden_states or ())} hidden states; layer {layer} missing"
            )
        frame_mask = model._get_feature_vector_attention_mask(
            result.hidden_states[0].shape[1], attention_mask
        ).unsqueeze(-1).to(result.hidden_states[layer].dtype)
        denominator = frame_mask.sum(1).clamp(min=1)
        hidden = result.hidden_states[layer] * frame_mask
        mean = hidden.sum(1) / denominator
        std = ((hidden * hidden).sum(1) / denominator - mean * mean).clamp(min=1e-8).sqrt()
        pooled = torch.cat([mean, std], dim=-1).float().cpu().numpy()
    if not np.all(np.isfinite(pooled)):
        raise RuntimeError("non-finite WavLM pooled feature")
    return pooled
