"""Verified local payload loader for the Mission 2 Whisper candidate.

The dispatcher remains responsible for ZIP validation, extraction, and
post-extraction member SHA checks. This module consumes only the extracted
directory and the already validated manifest supplied by that dispatcher.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import m2_whisper_feasibility_v2 as frontend
from .m2_whisper_checkpoint import (
    MAX_PREPROCESSOR_CONFIG_BYTES,
    read_verified_bytes_file,
)
from .m2_whisper_encoder_init import load_safetensors_state_verified, strict_load_encoder
from .m2_whisper_contract import (
    MODEL_REVISION,
    WHISPER_BLEND_SCHEMA_VERSION,
    WHISPER_MEDIUM_BLEND_SCHEMA_VERSION,
    WHISPER_MEDIUM_CONFIG_SHA256,
    WHISPER_MEDIUM_REVISION,
    WHISPER_MEDIUM_PREPROCESSOR_SHA256,
    WHISPER_SINGLE_SCHEMA_VERSION,
    VerifiedWhisperConfig,
    build_whisper_encoder,
    encoder_state_schema,
    read_verified_config_file,
    validate_whisper_manifest_contract,
    whisper_config_from_bytes,
)


def _require_zero_regularization(config: Any, encoder: Any) -> None:
    for name in (
        "dropout",
        "attention_dropout",
        "activation_dropout",
        "encoder_layerdrop",
        "decoder_layerdrop",
    ):
        value = getattr(config, name, None)
        if type(value) not in (int, float) or float(value) != 0.0:
            raise ValueError(f"Whisper config {name} must be exactly zero")
    if getattr(config, "apply_spec_augment", None) is not False:
        raise ValueError("Whisper apply_spec_augment must be False")
    for name in ("dropout", "layerdrop"):
        value = getattr(encoder, name, None)
        if type(value) not in (int, float) or float(value) != 0.0:
            raise ValueError(f"Whisper encoder {name} must be exactly zero")
    import torch.nn as nn

    for module in encoder.modules():
        if isinstance(module, nn.Dropout) and float(module.p) != 0.0:
            raise ValueError("Whisper encoder contains a nonzero dropout module")


def _preprocessor_from_verified_bytes(payload: bytes, window: str) -> Any:
    try:
        parsed = json.loads(
            payload.decode("utf-8", errors="strict"),
            object_pairs_hook=_reject_duplicate_pairs,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("preprocessor config must be strict UTF-8 JSON") from exc
    if type(parsed) is not dict:
        raise ValueError("preprocessor config JSON must be an object")
    from transformers import WhisperFeatureExtractor

    feature_window = "B" if window == "M" else window
    return WhisperFeatureExtractor.from_dict(
        parsed,
        chunk_length=frontend.WINDOW_SECONDS[feature_window],
        dither=0.0,
    )


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate preprocessor JSON key: {key!r}")
        result[key] = value
    return result


def _build_payload_model(encoder: Any, head: Any, extractor: Any) -> Any:
    import torch.nn as nn

    class WhisperPayload(nn.Module):
        def __init__(self, encoder_module: Any, head_module: Any, feature_extractor: Any):
            super().__init__()
            self.encoder = encoder_module
            self.head = head_module
            # Feature extractors are deliberately not nn.Module state.
            self.whisper_feature_extractor = feature_extractor

    model = WhisperPayload(encoder, head, extractor)
    model.eval()
    return model


def load_whisper_payload(extract_dir: str | Path, window: str, manifest: dict[str, Any]) -> Any:
    """Load one verified window payload from the dispatcher's extracted ZIP."""
    if type(window) is not str or window not in {"A", "B", "M"}:
        raise ValueError("window must be A, B, or M")
    if type(manifest) is not dict:
        raise TypeError("manifest must be a JSON object")
    members = manifest.get("members")
    member_names = ["manifest.json"]
    if type(members) is dict:
        member_names.extend(members.keys())
    validate_whisper_manifest_contract(manifest, member_names)

    schema_version = manifest["schema_version"]
    if schema_version == WHISPER_SINGLE_SCHEMA_VERSION:
        if manifest["window"] != window:
            raise ValueError("requested window does not match single-window manifest")
    elif schema_version == WHISPER_BLEND_SCHEMA_VERSION:
        if window not in manifest["windows"]:
            raise ValueError("requested window is absent from blend manifest")
    elif schema_version == WHISPER_MEDIUM_BLEND_SCHEMA_VERSION:
        if window not in manifest["windows"]:
            raise ValueError("requested window is absent from medium blend manifest")
    else:
        raise ValueError("unsupported Whisper schema for payload loading")

    root = Path(extract_dir)
    payload_prefix = f"whisper_{window}"
    payload_window = "B" if window == "M" else window
    config_path = root / payload_prefix / "config.json"
    preprocessor_path = root / payload_prefix / "preprocessor_config.json"
    encoder_path = root / payload_prefix / "encoder.safetensors"
    head_path = root / payload_prefix / "head.safetensors"
    member_sha = manifest["members"]

    verified_config: VerifiedWhisperConfig = read_verified_config_file(
        config_path,
        expected_sha256=member_sha[f"{payload_prefix}/config.json"],
    )
    preprocessor_bytes = read_verified_bytes_file(
        preprocessor_path,
        expected_sha256=member_sha[f"{payload_prefix}/preprocessor_config.json"],
        maximum_bytes=MAX_PREPROCESSOR_CONFIG_BYTES,
    )
    extractor = _preprocessor_from_verified_bytes(preprocessor_bytes, payload_window)

    parsed_config = whisper_config_from_bytes(verified_config.config_bytes)
    d_model = int(parsed_config.d_model)
    head_schema = {"weight": ([1, d_model], "F32"), "bias": ([1], "F32")}
    head_meta = {
        "format": "pt",
        "m2_payload": "whisper_head",
        "window": payload_window,
        "d_model": str(d_model),
    }
    verified_head = load_safetensors_state_verified(
        head_path,
        expected_sha256=member_sha[f"{payload_prefix}/head.safetensors"],
        expected_schema=head_schema,
        expected_metadata=head_meta,
    )

    encoder_identity = "medium" if window == "M" else "small"
    expected_config_sha = (
        WHISPER_MEDIUM_CONFIG_SHA256 if encoder_identity == "medium"
        else member_sha[f"{payload_prefix}/config.json"]
    )
    if verified_config.sha256 != expected_config_sha:
        raise ValueError("Whisper payload config SHA does not match its model identity")
    encoder = build_whisper_encoder(
        verified_config, manifest["attn_implementation"], identity=encoder_identity,
    )
    _require_zero_regularization(encoder.config, encoder)
    encoder_schema, schema_sha256 = encoder_state_schema(encoder)
    expected_encoder_schema = (
        manifest["medium_encoder_state_schema_sha256"]
        if encoder_identity == "medium" else manifest["encoder_state_schema_sha256"]
    )
    if schema_sha256 != expected_encoder_schema:
        raise ValueError(
            "Whisper encoder state schema SHA mismatch: "
            f"expected {expected_encoder_schema}, got {schema_sha256}"
        )

    encoder_meta = {
        "format": "pt",
        "m2_payload": "whisper_encoder",
        "window": payload_window,
        "attn_implementation": manifest["attn_implementation"],
        "model_revision": (
            WHISPER_MEDIUM_REVISION if encoder_identity == "medium" else MODEL_REVISION
        ),
    }
    verified_encoder = load_safetensors_state_verified(
        encoder_path,
        expected_sha256=member_sha[f"{payload_prefix}/encoder.safetensors"],
        expected_schema=encoder_schema,
        expected_metadata=encoder_meta,
    )
    strict_load_encoder(encoder, verified_encoder.tensors)
    encoder_state = encoder.state_dict()
    import torch

    for key, tensor in verified_encoder.tensors.items():
        if not torch.equal(encoder_state[key], tensor):
            raise ValueError(f"Whisper encoder state failed bitwise round-trip: {key!r}")

    if int(encoder.config.d_model) != d_model:
        raise ValueError("Whisper encoder d_model differs from verified config")
    import torch.nn as nn

    head = nn.Linear(d_model, 1)
    missing, unexpected = head.load_state_dict(verified_head.tensors, strict=True)
    if missing or unexpected:
        raise ValueError(f"Whisper head strict-load mismatch: {missing=}, {unexpected=}")
    for key, tensor in verified_head.tensors.items():
        if not torch.equal(head.state_dict()[key], tensor):
            raise ValueError(f"Whisper head state failed bitwise round-trip: {key!r}")

    model = _build_payload_model(encoder, head, extractor)
    model._m2_whisper_identity = encoder_identity
    model._m2_gradient_checkpointing = False
    model._m2_layer_recorder = None
    model._verified_payload_digests = {
        "config": verified_config.sha256,
        "preprocessor_config": member_sha[f"{payload_prefix}/preprocessor_config.json"],
        "encoder": verified_encoder.sha256,
        "head": verified_head.sha256,
    }
    return model


def extract_window_feature_from_payload(model: Any, window: Any, option: str):
    """Call the frozen frontend helper with the already verified extractor."""
    return frontend.extract_window_feature(model.whisper_feature_extractor, window, option)


def forward_feature_rows(model: Any, batch: dict[str, Any], option: str):
    """Keep the frozen feature-row forward function object unchanged."""
    return frontend.forward_feature_rows(model, batch, option)


def run_submission_m2_whisper(
    *, checkpoint_path: str | Path, audio_dir: str | Path, label_dir: str | Path,
    csv_out: str | Path, npz_out: str | Path, report_out: str | Path,
    variant_manifest_path: str | Path | None, frontier_allowlist_path: str | Path | None,
    device: str, threads: int, progress=None,
) -> dict[str, Any]:
    """Thin deployment entry; inference, adapter, and serialization live in one module."""
    from .m2_whisper_deployment import infer_v1_or_v2

    return infer_v1_or_v2(
        checkpoint_path=checkpoint_path, audio_dir=audio_dir, label_dir=label_dir,
        csv_out=csv_out, npz_out=npz_out, report_out=report_out,
        variant_manifest_path=variant_manifest_path,
        frontier_allowlist_path=frontier_allowlist_path, device=device, threads=threads,
        progress=progress,
    )


def run_submission_m2_frontier_v0(
    *, checkpoint_path: str | Path, audio_dir: str | Path, label_dir: str | Path,
    csv_out: str | Path, npz_out: str | Path, report_out: str | Path,
    frontier_allowlist_path: str | Path, progress=None,
) -> dict[str, Any]:
    """Thin V0 deployment entry; backend adaptation is centralized."""
    from .m2_whisper_deployment import run_v0

    return run_v0(
        frontier_zip_path=checkpoint_path, audio_dir=audio_dir, label_dir=label_dir,
        csv_out=csv_out, npz_out=npz_out, report_out=report_out,
        frontier_allowlist_path=frontier_allowlist_path, progress=progress,
    )
