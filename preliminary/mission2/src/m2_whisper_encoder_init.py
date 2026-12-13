"""Standard Safetensors loading for M2 Whisper source and deployment payloads."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from .m2_whisper_contract import SNAPSHOT_PREFIX_CANDIDATES


@dataclass(frozen=True)
class VerifiedState:
    tensors: dict[str, torch.Tensor]
    sha256: str
    metadata: dict[str, str]


def _resolve_model_file(path: str | Path) -> Path:
    source = Path(path)
    return source / "model.safetensors" if source.is_dir() else source


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified_digest(path: Path, expected_sha256: str) -> str:
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("expected_sha256 must be a 64-character SHA-256")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"Safetensors SHA mismatch: expected {expected_sha256}, got {actual}")
    return actual


def _dtype_name(tensor: torch.Tensor) -> str:
    return {
        torch.float32: "F32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.bool: "BOOL",
    }.get(tensor.dtype, str(tensor.dtype).removeprefix("torch."))


def load_pretrained_encoder_state(
    *,
    snapshot_model_path: str | Path,
    expected_sha256: str,
    encoder: Any,
    prefix_candidates: tuple[str, ...] = SNAPSHOT_PREFIX_CANDIDATES,
) -> VerifiedState:
    """Verify snapshot bytes, map exactly one encoder prefix, and strict-check tensors."""
    from safetensors import safe_open

    path = _resolve_model_file(snapshot_model_path)
    digest = _verified_digest(path, expected_sha256)
    expected = encoder.state_dict()
    if not expected:
        raise ValueError("expected WhisperEncoder state is empty")
    expected_shapes = {key: tuple(value.shape) for key, value in expected.items()}
    expected_dtypes = {key: _dtype_name(value) for key, value in expected.items()}

    with safe_open(str(path), framework="pt", device="cpu") as archive:
        source_keys = set(archive.keys())
        matches: list[tuple[str, dict[str, str]]] = []
        for prefix in prefix_candidates:
            mapping = {key[len(prefix):]: key for key in source_keys if key.startswith(prefix)}
            if set(mapping) == set(expected):
                matches.append((prefix, mapping))
        if len(matches) != 1:
            candidates = [prefix for prefix, _ in matches]
            raise ValueError(
                "snapshot must match exactly one encoder key prefix; "
                f"matching_prefixes={candidates}, expected_keys={len(expected)}"
            )
        _, mapping = matches[0]
        tensors: dict[str, torch.Tensor] = {}
        for index, (target_key, source_key) in enumerate(mapping.items(), start=1):
            view = archive.get_slice(source_key)
            shape = tuple(view.get_shape())
            dtype = view.get_dtype()
            if shape != expected_shapes[target_key] or dtype != expected_dtypes[target_key]:
                raise ValueError(
                    f"snapshot tensor schema mismatch for {target_key!r}: "
                    f"shape={shape}, dtype={dtype}, expected_shape={expected_shapes[target_key]}, "
                    f"expected_dtype={expected_dtypes[target_key]}"
                )
            tensors[target_key] = archive.get_tensor(source_key)
            if index % 64 == 0 and len(tensors) != index:
                raise AssertionError("snapshot encoder tensor accounting mismatch")
    if set(tensors) != set(expected):
        raise ValueError("mapped snapshot encoder state differs from expected keys")
    return VerifiedState(tensors=tensors, sha256=digest, metadata={})


def load_safetensors_state_verified(
    path: str | Path,
    *,
    expected_sha256: str,
    expected_schema: Mapping[str, tuple[list[int] | tuple[int, ...], str]],
    expected_metadata: Mapping[str, str] | None = None,
    load_tensors: bool = True,
) -> VerifiedState:
    """Load a deployment state after digest, header, metadata, shape and dtype checks."""
    from safetensors import safe_open

    source = Path(path)
    digest = _verified_digest(source, expected_sha256)
    with safe_open(str(source), framework="pt", device="cpu") as archive:
        keys = set(archive.keys())
        if keys != set(expected_schema):
            raise ValueError(
                f"Safetensors key mismatch: missing={sorted(set(expected_schema)-keys)}, "
                f"extra={sorted(keys-set(expected_schema))}"
            )
        metadata = archive.metadata() or {}
        if expected_metadata is not None and metadata != dict(expected_metadata):
            raise ValueError("Safetensors metadata mismatch")
        tensors: dict[str, torch.Tensor] = {}
        for key, (expected_shape, expected_dtype) in expected_schema.items():
            view = archive.get_slice(key)
            actual_shape = tuple(view.get_shape())
            actual_dtype = view.get_dtype()
            if actual_shape != tuple(expected_shape) or actual_dtype != expected_dtype:
                raise ValueError(
                    f"Safetensors schema mismatch for {key!r}: "
                    f"shape={actual_shape}, dtype={actual_dtype}, "
                    f"expected_shape={tuple(expected_shape)}, expected_dtype={expected_dtype}"
                )
            if load_tensors:
                tensors[key] = archive.get_tensor(key)
    return VerifiedState(tensors=tensors, sha256=digest, metadata=dict(metadata))


def strict_load_encoder(encoder: Any, state: Mapping[str, torch.Tensor]) -> None:
    missing, unexpected = encoder.load_state_dict(dict(state), strict=True)
    if missing or unexpected:
        raise ValueError(f"Whisper encoder strict-load mismatch: {missing=}, {unexpected=}")
