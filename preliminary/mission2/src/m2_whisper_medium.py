"""Shared Whisper-medium window-B encoder, pooling, and checkpointing path."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence


@dataclass
class MediumLayerRecorder:
    """Observe which encoder layers were wrapped by activation checkpointing."""

    indices: list[int] = field(default_factory=list)
    total_calls: int = 0
    forward_calls: int = 0
    _calls_at_forward_start: int = 0

    def begin_forward(self) -> None:
        self.indices.clear()
        self._calls_at_forward_start = self.total_calls
        self.forward_calls += 1

    def record(self, index: int) -> None:
        self.indices.append(int(index))
        self.total_calls += 1

    def assert_forward(self, *, checkpointing: bool, layer_count: int) -> None:
        import torch

        expected = (
            list(range(layer_count))
            if checkpointing and torch.is_grad_enabled()
            else []
        )
        if self.indices != expected:
            raise RuntimeError(
                "medium checkpointed layer sequence mismatch: "
                f"expected={expected}, got={self.indices}"
            )
        expected_delta = len(expected)
        actual_delta = self.total_calls - self._calls_at_forward_start
        if actual_delta != expected_delta:
            raise RuntimeError(
                "medium checkpointed layer counter mismatch: "
                f"expected_delta={expected_delta}, got={actual_delta}"
            )

    def snapshot(self) -> dict[str, Any]:
        return {
            "last_forward_layer_indices": list(self.indices),
            "checkpointed_layer_call_count": int(self.total_calls),
            "forward_call_count": int(self.forward_calls),
        }


def run_window_b_layers(
    layers: Sequence[Any], hidden: Any, mask: Any, *,
    checkpointing: bool, recorder: MediumLayerRecorder,
) -> Any:
    """Run all encoder blocks, optionally recording non-reentrant checkpoints."""
    import torch
    from torch.utils.checkpoint import checkpoint

    if type(checkpointing) is not bool:
        raise TypeError("checkpointing must be bool")
    if not isinstance(recorder, MediumLayerRecorder):
        raise TypeError("recorder must be MediumLayerRecorder")
    if len(layers) != 24:
        raise ValueError(f"Whisper-medium expects 24 encoder layers, got {len(layers)}")
    recorder.begin_forward()
    use_checkpoint = checkpointing and torch.is_grad_enabled()
    for index, layer in enumerate(layers):
        def layer_fn(hidden_arg: Any, mask_arg: Any, *, _layer: Any = layer) -> Any:
            result = _layer(hidden_arg, attention_mask=mask_arg)
            if hasattr(result, "last_hidden_state"):
                return result.last_hidden_state
            if isinstance(result, (tuple, list)):
                return result[0]
            return result

        if use_checkpoint:
            recorder.record(index)
            hidden = checkpoint(
                layer_fn, hidden, mask,
                use_reentrant=False, preserve_rng_state=True,
            )
        else:
            hidden = layer_fn(hidden, mask)
    recorder.assert_forward(checkpointing=checkpointing, layer_count=len(layers))
    return hidden


def encode_medium_window_b(
    encoder: Any, features: Any, *, checkpointing: bool = False,
    recorder: MediumLayerRecorder | None = None,
) -> Any:
    """Encode fixed 8-second B windows; cropping and valid-frame pooling are shared."""
    import torch.nn.functional as F

    if features.ndim != 3 or tuple(features.shape[1:]) != (80, 800):
        raise ValueError(f"medium window-B input must be (batch,80,800), got {tuple(features.shape)}")
    if int(encoder.config.d_model) != 1024 or len(encoder.layers) != 24:
        raise ValueError("medium encoder identity/geometry mismatch")
    if float(encoder.dropout) != 0.0 or float(encoder.layerdrop) != 0.0:
        raise ValueError("medium encoder dropout/layerdrop must remain zero")
    recorder = recorder or MediumLayerRecorder()
    hidden = F.gelu(encoder.conv1(features))
    hidden = F.gelu(encoder.conv2(hidden)).permute(0, 2, 1)
    positions = encoder.embed_positions.weight[: hidden.shape[1]].to(
        device=hidden.device, dtype=hidden.dtype,
    )
    if hidden.shape[1] != 400 or positions.shape[0] != 400:
        raise ValueError("medium window-B encoder must use exactly 400 positions")
    hidden = hidden + positions.unsqueeze(0)
    hidden = F.dropout(hidden, p=0.0, training=encoder.training)
    hidden = run_window_b_layers(
        encoder.layers, hidden, None, checkpointing=checkpointing, recorder=recorder,
    )
    return encoder.layer_norm(hidden)


def forward_medium_feature_rows(
    classifier: Any, batch: dict[str, Any], option: str,
) -> Any:
    """Shared trainer/runner/dispatcher pooling and classification function."""
    import torch
    from . import m2_whisper_feasibility_v2 as frontend

    if option != "B":
        raise ValueError("Whisper-medium supports window B only")
    flat: list[Any] = []
    valid: list[int] = []
    owners: list[int] = []
    for owner, (row_features, row_valid) in enumerate(
        zip(batch["features"], batch["valid_frames"], strict=True)
    ):
        if row_features.shape[0] != len(row_valid):
            raise ValueError("medium window feature/valid-frame count mismatch")
        for window_index in range(row_features.shape[0]):
            flat.append(row_features[window_index])
            valid.append(int(row_valid[window_index]))
            owners.append(owner)
    if not flat:
        raise ValueError("medium feature batch contains no windows")
    encoded = encode_medium_window_b(
        classifier.encoder,
        torch.stack(flat, dim=0),
        checkpointing=bool(getattr(classifier, "_m2_gradient_checkpointing", False)),
        recorder=getattr(classifier, "_m2_layer_recorder", None),
    )
    pooled = frontend.pool_window_frames(encoded, owners, valid, len(batch["features"]))
    return classifier.head(pooled).reshape(-1)


def medium_canary(extractor: Any) -> dict[str, Any]:
    """Exercise the pinned crop/window/feature contract without model weights."""
    import numpy as np
    from . import m2_whisper_feasibility_v2 as frontend

    cases = (
        ("exact_8s", np.zeros(128_000, dtype=np.float32), [400]),
        ("short_0_3s", np.zeros(4_800, dtype=np.float32), [15]),
        ("silent_8s", np.zeros(128_000, dtype=np.float32), [400]),
        ("exact_20s", np.zeros(320_000, dtype=np.float32), [400, 400, 200]),
    )
    results = []
    for name, waveform, expected_valid in cases:
        windows = frontend.split_into_windows(waveform, 128_000)
        valid = [window.valid_frames for window in windows]
        if valid != expected_valid or sum(window.sample_count for window in windows) != len(waveform):
            raise AssertionError(f"medium canary window split mismatch for {name}")
        features = [frontend.extract_window_feature(extractor, window, "B") for window in windows]
        if any(feature.shape != (80, 800) or feature.dtype != np.float32
               or not np.isfinite(feature).all() for feature in features):
            raise AssertionError(f"medium canary feature mismatch for {name}")
        results.append({
            "name": name, "sample_count": int(len(waveform)),
            "window_count": len(windows), "valid_frames": valid,
            "feature_shapes": [list(feature.shape) for feature in features],
            "encoder_positions": [400 for _ in windows],
            "preserved_samples": sum(window.sample_count for window in windows),
        })
    return {"window": "B", "hidden_size": 1024, "cases": results}


def medium_encoder_canary(encoder: Any, extractor: Any) -> dict[str, Any]:
    """Run the feature/window canaries through the actual 24-layer encoder."""
    import numpy as np
    import torch
    from . import m2_whisper_feasibility_v2 as frontend

    device = next(encoder.parameters()).device
    encoder.eval()
    feature_report = medium_canary(extractor)
    cases = (
        ("exact_8s", np.zeros(128_000, dtype=np.float32)),
        ("short_0_3s", np.zeros(4_800, dtype=np.float32)),
        ("silent_8s", np.zeros(128_000, dtype=np.float32)),
        ("exact_20s", np.zeros(320_000, dtype=np.float32)),
    )
    encoded_reports = []
    with torch.inference_mode():
        for name, waveform in cases:
            windows = frontend.split_into_windows(waveform, 128_000)
            features = [frontend.extract_window_feature(extractor, window, "B") for window in windows]
            encoded = encode_medium_window_b(
                encoder, torch.from_numpy(np.stack(features)).to(device), checkpointing=False,
                recorder=MediumLayerRecorder(),
            )
            if tuple(encoded.shape) != (len(windows), 400, 1024):
                raise AssertionError(f"medium encoder output shape mismatch for {name}: {tuple(encoded.shape)}")
            if not torch.isfinite(encoded).all():
                raise AssertionError(f"medium encoder output is non-finite for {name}")
            pooled = frontend.pool_window_frames(
                encoded, list(range(len(windows))), [window.valid_frames for window in windows],
                len(windows),
            )
            if tuple(pooled.shape) != (len(windows), 1024) or not torch.isfinite(pooled).all():
                raise AssertionError(f"medium valid-frame pooling mismatch for {name}")
            encoded_reports.append({
                "name": name, "input_features": [list(item.shape) for item in features],
                "encoder_output": list(encoded.shape),
                "valid_frames": [int(window.valid_frames) for window in windows],
                "pooled_shape": list(pooled.shape),
                "finite": True,
            })
    return {**feature_report, "encoder_cases": encoded_reports}


def load_medium_checkpoint_dir(
    checkpoint_dir: str | Path, *, config_path: str | Path, device: Any = "cpu",
    attn_implementation: str = "sdpa",
) -> tuple[Any, dict[str, Any], dict[str, str]]:
    """Load an immutable medium epoch directory using its exact 24-key meta."""
    from .m2_whisper_contract import (
        WHISPER_MEDIUM_CONFIG_SHA256,
        WHISPER_MEDIUM_TRAINING_SOURCE_FIELDS,
        _reject_duplicate_json_keys,
        _validate_medium_training_source,
        build_whisper_encoder,
        encoder_state_schema,
        read_verified_config_file,
    )
    from .m2_whisper_encoder_init import load_safetensors_state_verified, strict_load_encoder

    root = Path(checkpoint_dir)
    if root.name not in {"epoch1", "epoch2"} or root.is_symlink() or not root.is_dir():
        raise ValueError("medium checkpoint must be a regular epoch1/epoch2 directory")
    expected_files = {"checkpoint_meta.json", "encoder.safetensors", "head.safetensors"}
    children = list(root.iterdir())
    if {path.name for path in children} != expected_files or any(
        path.is_symlink() or not path.is_file() for path in children
    ):
        raise ValueError("medium checkpoint directory member set/type mismatch")
    meta_path = root / "checkpoint_meta.json"
    meta_bytes = meta_path.read_bytes()
    meta = json.loads(
        meta_bytes.decode("utf-8", errors="strict"),
        object_pairs_hook=_reject_duplicate_json_keys,
    )
    expected_fields = WHISPER_MEDIUM_TRAINING_SOURCE_FIELDS - {"epoch_checkpoint_meta_sha256"}
    if type(meta) is not dict or set(meta) != expected_fields:
        raise ValueError("medium checkpoint_meta fields differ from the exact 24-key schema")
    meta_sha = hashlib.sha256(meta_bytes).hexdigest()
    source_payload = {**meta, "epoch_checkpoint_meta_sha256": meta_sha}
    _validate_medium_training_source(
        source_payload,
        {
            "whisper_M/encoder.safetensors": meta.get("epoch_encoder_sha256"),
            "whisper_M/head.safetensors": meta.get("epoch_head_sha256"),
        },
        expected_epoch=int(root.name.removeprefix("epoch")),
    )
    expected_epoch = int(root.name.removeprefix("epoch"))
    if type(meta.get("epoch")) is not int or meta["epoch"] != expected_epoch:
        raise ValueError("medium checkpoint epoch does not match its directory")
    encoder_path, head_path = root / "encoder.safetensors", root / "head.safetensors"
    encoder_sha = _sha256_file(encoder_path)
    head_sha = _sha256_file(head_path)
    if meta["epoch_encoder_sha256"] != encoder_sha or meta["epoch_head_sha256"] != head_sha:
        raise ValueError("medium checkpoint payload SHA mismatch")
    if meta["medium_config_sha256"] != WHISPER_MEDIUM_CONFIG_SHA256:
        raise ValueError("medium checkpoint model config SHA mismatch")
    verified = read_verified_config_file(config_path, expected_sha256=WHISPER_MEDIUM_CONFIG_SHA256)
    encoder = build_whisper_encoder(verified, attn_implementation, identity="medium")
    encoder_schema, schema_sha = encoder_state_schema(encoder)
    enc_state = load_safetensors_state_verified(
        encoder_path,
        expected_sha256=encoder_sha,
        expected_schema=encoder_schema,
        expected_metadata={
            "format": "pt", "m2_payload": "whisper_encoder", "window": "B",
            "attn_implementation": attn_implementation,
            "model_revision": meta["medium_model_revision"],
        },
    )
    strict_load_encoder(encoder, enc_state.tensors)
    head = __import__("torch").nn.Linear(1024, 1)
    head_state = load_safetensors_state_verified(
        head_path,
        expected_sha256=head_sha,
        expected_schema={"weight": ([1, 1024], "F32"), "bias": ([1], "F32")},
        expected_metadata={
            "format": "pt", "m2_payload": "whisper_head", "window": "B", "d_model": "1024",
        },
    )
    missing, unexpected = head.load_state_dict(dict(head_state.tensors), strict=True)
    if missing or unexpected:
        raise ValueError("medium head state keys mismatch")
    from . import m2_whisper_feasibility_v2 as frontend

    model = frontend._classifier_holder(encoder, head, identity="medium").to(device)
    model.eval()
    return model, meta, {
        "checkpoint_meta_sha256": meta_sha,
        "encoder_sha256": encoder_sha,
        "head_sha256": head_sha,
        "encoder_state_schema_sha256": schema_sha,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
