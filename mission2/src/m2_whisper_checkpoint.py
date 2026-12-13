"""Checkpoint and verified safetensors readers for the M2 Whisper candidate.

This module intentionally keeps heavyweight imports local to the functions that
need them.  Its B6 reader hashes and consumes one regular-file descriptor and
retains only state-dict ranges selected by an independently derived schema.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
import time
import ctypes
import errno
import fcntl
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence


MAX_INPUT_FILE_BYTES = 16 * 1024**3
MAX_HEADER_BYTES = 16 * 1024**2
STREAM_CHUNK_BYTES = 4 * 1024**2
MAX_TENSOR_ENTRIES = 8192
MAX_METADATA_ENTRIES = 4096
MAX_TENSOR_RANK = 32
MAX_TENSOR_NAME_UTF8_BYTES = 4096
MAX_METADATA_KEY_UTF8_BYTES = 4096
MAX_METADATA_VALUE_UTF8_BYTES = 4096
MAX_PREPROCESSOR_CONFIG_BYTES = 1024**2
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Byte-aligned dtypes accepted by this reader.  Sub-byte F4/F6 are deliberately
# rejected; this reader never materializes them and does not guess packing.
_DTYPE_ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2FNUZ": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
    "C64": 8,
}


@dataclass(frozen=True)
class _TensorRecord:
    source_name: str
    state_name: str | None
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int
    numel: int


@dataclass(frozen=True)
class VerifiedTensorState:
    """Selected tensors constructed only after the consumed file digest passes."""

    tensors: Mapping[str, Any]
    sha256: str
    file_size: int
    header_size: int
    source_identity: tuple[int, int, int]
    selected_prefix: str | None
    metadata: Mapping[str, str]
    ignored_key_count: int
    ignored_keys_sorted_sha256: str


class SnapshotEncoderState(dict[str, Any]):
    """State mapping with in-memory verification diagnostics for its caller."""

    def __init__(self, tensors: Mapping[str, Any], verification_record: dict[str, Any]):
        super().__init__(tensors)
        self.verification_record = dict(verification_record)


def _validate_expected_schema(
    expected_schema: Mapping[str, tuple[Sequence[int], str]],
) -> dict[str, tuple[tuple[int, ...], str]]:
    if not isinstance(expected_schema, Mapping) or not expected_schema:
        raise TypeError("expected_schema must be a non-empty mapping")
    if len(expected_schema) > MAX_TENSOR_ENTRIES:
        raise ValueError("expected state schema exceeds the tensor-entry cap")
    normalized: dict[str, tuple[tuple[int, ...], str]] = {}
    for name, spec in expected_schema.items():
        if type(name) is not str or not name:
            raise TypeError("expected state keys must be non-empty strings")
        if len(name.encode("utf-8", errors="strict")) > MAX_TENSOR_NAME_UTF8_BYTES:
            raise ValueError("expected state key exceeds the name cap")
        if type(spec) is not tuple or len(spec) != 2:
            raise TypeError(f"invalid expected schema entry for {name!r}")
        raw_shape, dtype = spec
        if not isinstance(raw_shape, Sequence) or isinstance(raw_shape, (str, bytes)):
            raise TypeError(f"expected shape for {name!r} must be a sequence")
        if type(dtype) is not str or dtype not in _DTYPE_ITEMSIZE:
            raise ValueError(f"unsupported expected dtype for {name!r}: {dtype!r}")
        shape: list[int] = []
        numel = 1
        if len(raw_shape) > MAX_TENSOR_RANK:
            raise ValueError(f"expected rank exceeds the cap for {name!r}")
        for dim in raw_shape:
            if type(dim) is not int or dim < 0 or dim > _UINT64_MAX:
                raise ValueError(f"invalid expected dimension for {name!r}")
            numel *= dim
            if numel > _UINT64_MAX:
                raise ValueError(f"expected shape product overflow for {name!r}")
            shape.append(dim)
        if numel == 0:
            raise ValueError(f"selected expected tensor must be non-empty: {name!r}")
        if dtype != "F32":
            raise ValueError(f"Whisper state tensors must be F32: {name!r}")
        normalized[name] = (tuple(shape), dtype)
    selected_bytes = sum(
        math.prod(shape) * _DTYPE_ITEMSIZE[dtype]
        for shape, dtype in normalized.values()
    )
    if selected_bytes > MAX_INPUT_FILE_BYTES - 8:
        raise ValueError("expected selected tensor buffers exceed the file-size bound")
    return normalized


def _validate_expected_metadata(
    expected_metadata: Mapping[str, str] | None,
) -> dict[str, str] | None:
    if expected_metadata is None:
        return None
    if not isinstance(expected_metadata, Mapping):
        raise TypeError("expected_metadata must be a string-to-string mapping")
    if len(expected_metadata) > MAX_METADATA_ENTRIES:
        raise ValueError("expected metadata exceeds the entry cap")
    normalized: dict[str, str] = {}
    for key, value in expected_metadata.items():
        if type(key) is not str or type(value) is not str:
            raise TypeError("expected metadata keys and values must be strings")
        _utf8_size(key, description="expected metadata key", maximum=MAX_METADATA_KEY_UTF8_BYTES)
        _utf8_size(
            value,
            description="expected metadata value",
            maximum=MAX_METADATA_VALUE_UTF8_BYTES,
        )
        normalized[key] = value
    return normalized


def _reject_duplicate_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate safetensors header key: {key!r}")
        result[key] = value
    return result


def _utf8_size(value: str, *, description: str, maximum: int) -> int:
    try:
        size = len(value.encode("utf-8", errors="strict"))
    except UnicodeError as exc:
        raise ValueError(f"invalid UTF-8 {description}") from exc
    if size > maximum:
        raise ValueError(f"{description} exceeds the byte cap")
    return size


def _parse_header(header_bytes: bytes, payload_size: int) -> tuple[dict[str, _TensorRecord], dict[str, str]]:
    if not header_bytes or header_bytes[:1] != b"{":
        raise ValueError("safetensors header must begin with an object")
    last_json_byte = len(header_bytes) - 1
    while last_json_byte >= 0 and header_bytes[last_json_byte] == 0x20:
        last_json_byte -= 1
    if last_json_byte < 0 or header_bytes[last_json_byte] != ord("}"):
        raise ValueError("safetensors header may only end in an object plus ASCII-space padding")
    try:
        # json.loads accepts the allowed trailing ASCII spaces. Decode the
        # original bounded buffer directly to avoid a second 16 MiB rstrip copy.
        header_text = header_bytes.decode("utf-8", errors="strict")
        header = json.loads(header_text, object_pairs_hook=_reject_duplicate_object_pairs)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid safetensors UTF-8/JSON header") from exc
    if type(header) is not dict:
        raise ValueError("safetensors header must be an object")

    metadata: dict[str, str] = {}
    if "__metadata__" in header:
        raw_metadata = header.pop("__metadata__")
        if type(raw_metadata) is not dict or len(raw_metadata) > MAX_METADATA_ENTRIES:
            raise ValueError("invalid safetensors __metadata__ map")
        for key, value in raw_metadata.items():
            if type(key) is not str or type(value) is not str:
                raise ValueError("safetensors metadata keys and values must be strings")
            _utf8_size(key, description="metadata key", maximum=MAX_METADATA_KEY_UTF8_BYTES)
            _utf8_size(value, description="metadata value", maximum=MAX_METADATA_VALUE_UTF8_BYTES)
            metadata[key] = value

    if len(header) > MAX_TENSOR_ENTRIES:
        raise ValueError("safetensors tensor count exceeds the cap")

    records: dict[str, _TensorRecord] = {}
    for source_name, raw in header.items():
        if type(source_name) is not str or not source_name:
            raise ValueError("tensor names must be non-empty strings")
        _utf8_size(
            source_name,
            description="tensor name",
            maximum=MAX_TENSOR_NAME_UTF8_BYTES,
        )
        if type(raw) is not dict or set(raw) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"invalid tensor header fields for {source_name!r}")
        dtype = raw["dtype"]
        shape_raw = raw["shape"]
        offsets = raw["data_offsets"]
        if type(dtype) is not str or dtype not in _DTYPE_ITEMSIZE:
            raise ValueError(f"unsupported safetensors dtype for {source_name!r}: {dtype!r}")
        if type(shape_raw) is not list or len(shape_raw) > MAX_TENSOR_RANK:
            raise ValueError(f"invalid tensor rank for {source_name!r}")
        shape: list[int] = []
        numel = 1
        for dim in shape_raw:
            if type(dim) is not int or dim < 0 or dim > _UINT64_MAX:
                raise ValueError(f"invalid dimension for {source_name!r}")
            numel *= dim
            if numel > _UINT64_MAX:
                raise ValueError(f"tensor element-count overflow for {source_name!r}")
            shape.append(dim)
        byte_count = numel * _DTYPE_ITEMSIZE[dtype]
        if byte_count > _UINT64_MAX:
            raise ValueError(f"tensor byte-count overflow for {source_name!r}")
        if type(offsets) is not list or len(offsets) != 2:
            raise ValueError(f"invalid data_offsets for {source_name!r}")
        begin, end = offsets
        if (
            type(begin) is not int
            or type(end) is not int
            or begin < 0
            or end < begin
            or begin > _UINT64_MAX
            or end > _UINT64_MAX
            or end > payload_size
        ):
            raise ValueError(f"out-of-range data_offsets for {source_name!r}")
        if end - begin != byte_count:
            raise ValueError(f"shape/dtype/offset size mismatch for {source_name!r}")
        records[source_name] = _TensorRecord(
            source_name=source_name,
            state_name=None,
            dtype=dtype,
            shape=tuple(shape),
            begin=begin,
            end=end,
            numel=numel,
        )

    cursor = 0
    ordered = sorted(records.values(), key=lambda item: (item.begin, item.end, item.source_name))
    for record in ordered:
        if record.begin != cursor:
            raise ValueError("safetensors payload ranges contain an overlap or gap")
        cursor = record.end
    if cursor != payload_size:
        raise ValueError("safetensors payload has an unindexed tail")
    return records, metadata


def _select_state_records(
    records: Mapping[str, _TensorRecord],
    expected_schema: Mapping[str, tuple[tuple[int, ...], str]],
    prefix_candidates: Sequence[str],
) -> tuple[dict[str, _TensorRecord], str | None, tuple[str, ...]]:
    expected_keys = set(expected_schema)
    selected_prefix: str | None = None
    if prefix_candidates:
        if type(prefix_candidates) not in (tuple, list) or not prefix_candidates:
            raise TypeError("prefix_candidates must be a non-empty tuple/list")
        if any(type(prefix) is not str or not prefix for prefix in prefix_candidates):
            raise TypeError("prefix candidates must be non-empty strings")
        matching: list[tuple[str, dict[str, _TensorRecord]]] = []
        for prefix in prefix_candidates:
            mapped: dict[str, _TensorRecord] = {}
            duplicate = False
            for source_name, record in records.items():
                if source_name.startswith(prefix):
                    state_name = source_name[len(prefix) :]
                    if state_name in mapped:
                        duplicate = True
                        break
                    mapped[state_name] = _TensorRecord(
                        source_name=source_name,
                        state_name=state_name,
                        dtype=record.dtype,
                        shape=record.shape,
                        begin=record.begin,
                        end=record.end,
                        numel=record.numel,
                    )
            if not duplicate and set(mapped) == expected_keys:
                matching.append((prefix, mapped))
        if len(matching) != 1:
            raise ValueError(
                "snapshot prefix selection must match exactly one candidate; "
                f"matched={[item[0] for item in matching]!r}"
            )
        selected_prefix, selected = matching[0]
    else:
        if set(records) != expected_keys:
            missing = sorted(expected_keys - set(records))
            extra = sorted(set(records) - expected_keys)
            raise ValueError(f"exact state key mismatch; missing={missing!r}, extra={extra!r}")
        selected = {
            name: _TensorRecord(
                source_name=record.source_name,
                state_name=name,
                dtype=record.dtype,
                shape=record.shape,
                begin=record.begin,
                end=record.end,
                numel=record.numel,
            )
            for name, record in records.items()
        }

    for state_name, expected in expected_schema.items():
        record = selected[state_name]
        if record.shape != expected[0] or record.dtype != expected[1]:
            raise ValueError(
                f"tensor schema mismatch for {state_name!r}: "
                f"got={(record.shape, record.dtype)!r}, expected={expected!r}"
            )
    ignored = tuple(sorted(set(records) - {record.source_name for record in selected.values()}))
    if len(ignored) > MAX_TENSOR_ENTRIES:
        raise ValueError("ignored tensor count exceeds the cap")
    return selected, selected_prefix, ignored


def _read_exact(fd: int, count: int, *, description: str) -> bytearray:
    """Read a bounded prefix without retaining a second joined copy."""
    if type(count) is not int or count < 0:
        raise ValueError("read length must be a non-negative integer")
    result = bytearray(count)
    offset = 0
    while offset < count:
        # Keep transient read allocations bounded independently of the header
        # cap (16 MiB) and never grow an append-only bytearray geometrically.
        chunk = os.read(fd, min(count - offset, STREAM_CHUNK_BYTES))
        if not chunk:
            raise ValueError(f"short read while reading {description}")
        result[offset : offset + len(chunk)] = chunk
        offset += len(chunk)
    return result


def _progress_event(completed: int, total: int, started: float) -> dict[str, Any]:
    return {
        "completed_bytes": completed,
        "total_bytes": total,
        "elapsed_seconds": max(0.0, time.monotonic() - started),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
    }


def _notify_progress(
    callback: Any,
    *,
    completed: int,
    total: int,
    started: float,
    last_completed: int,
    last_time: float,
    force: bool = False,
) -> tuple[int, float]:
    now = time.monotonic()
    if callback is not None and (
        force or completed - last_completed >= 256 * 1024**2 or now - last_time >= 30.0
    ):
        callback(_progress_event(completed, total, started))
        return completed, now
    return last_completed, last_time


def load_verified_safetensors_state(
    path: str | os.PathLike[str],
    *,
    expected_sha256: str,
    expected_schema: Mapping[str, tuple[Sequence[int], str]],
    prefix_candidates: Sequence[str] = (),
    expected_metadata: Mapping[str, str] | None = None,
    progress_callback: Any = None,
) -> VerifiedTensorState:
    """Hash and consume a safetensors file through one hardened FD.

    The expected schema is derived by the caller from the already configured
    encoder/head.  Only after the entire input digest matches are selected
    F32 byte ranges converted to CPU tensors.
    """
    if type(expected_sha256) is not str or _SHA256_RE.fullmatch(expected_sha256) is None:
        raise ValueError("expected_sha256 must be 64 lowercase hexadecimal characters")
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("path must be str or os.PathLike")
    schema = _validate_expected_schema(expected_schema)
    metadata_schema = _validate_expected_metadata(expected_metadata)
    prefixes: tuple[str, ...]
    if type(prefix_candidates) is tuple:
        prefixes = prefix_candidates
    elif type(prefix_candidates) is list:
        prefixes = tuple(prefix_candidates)
    else:
        raise TypeError("prefix_candidates must be a tuple or list")
    if any(type(prefix) is not str or not prefix for prefix in prefixes):
        raise ValueError("prefix_candidates must contain non-empty strings")
    if len(set(prefixes)) != len(prefixes):
        raise ValueError("prefix_candidates must not contain duplicates")
    if prefixes and "embed_positions.weight" not in schema:
        raise ValueError("snapshot encoder schema must include embed_positions.weight")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable")
    # Local import avoids a cycle and preserves the contract module's light
    # import behavior.  The helper owns all lstat/open/fstat race checks.
    from .m2_whisper_contract import _open_verified_regular_fd

    source_path = os.fspath(path)
    fd, initial_stat = _open_verified_regular_fd(source_path)
    selected_buffers: dict[str, bytearray] = {}
    try:
        file_size = initial_stat.st_size
        if type(file_size) is not int or file_size < 8 or file_size > MAX_INPUT_FILE_BYTES:
            raise ValueError("safetensors file size is outside the accepted bounds")
        hasher = hashlib.sha256()
        started = time.monotonic()
        last_completed = 0
        last_time = started
        last_completed, last_time = _notify_progress(
            progress_callback,
            completed=0,
            total=file_size,
            started=started,
            last_completed=last_completed,
            last_time=last_time,
            force=True,
        )
        length_prefix = _read_exact(fd, 8, description="safetensors header length")
        hasher.update(length_prefix)
        header_size = int.from_bytes(length_prefix, byteorder="little", signed=False)
        if header_size > MAX_HEADER_BYTES or header_size > file_size - 8:
            raise ValueError("safetensors header size is outside the accepted bounds")
        header_bytes = _read_exact(fd, header_size, description="safetensors header")
        hasher.update(header_bytes)
        last_completed, last_time = _notify_progress(
            progress_callback,
            completed=8 + header_size,
            total=file_size,
            started=started,
            last_completed=last_completed,
            last_time=last_time,
        )
        payload_size = file_size - 8 - header_size
        records, metadata = _parse_header(header_bytes, payload_size)
        if metadata_schema is not None and metadata != metadata_schema:
            raise ValueError(
                f"safetensors metadata mismatch: got={metadata!r}, expected={metadata_schema!r}"
            )
        selected, selected_prefix, ignored_names = _select_state_records(
            records, schema, prefixes
        )
        selected_buffers = {
            state_name: bytearray(record.end - record.begin)
            for state_name, record in selected.items()
        }
        selected_by_range = sorted(
            selected.items(), key=lambda item: (item[1].begin, item[1].end, item[0])
        )

        payload_cursor = 0
        range_index = 0
        while payload_cursor < payload_size:
            request_size = min(STREAM_CHUNK_BYTES, payload_size - payload_cursor)
            chunk = os.read(fd, request_size)
            if not chunk:
                raise ValueError("short read in safetensors payload")
            hasher.update(chunk)
            chunk_start = payload_cursor
            chunk_end = chunk_start + len(chunk)
            while range_index < len(selected_by_range):
                state_name, record = selected_by_range[range_index]
                if record.begin >= chunk_end:
                    break
                overlap_start = max(chunk_start, record.begin)
                overlap_end = min(chunk_end, record.end)
                if overlap_start < overlap_end:
                    source_start = overlap_start - chunk_start
                    source_end = overlap_end - chunk_start
                    target_start = overlap_start - record.begin
                    target_end = target_start + (source_end - source_start)
                    selected_buffers[state_name][target_start:target_end] = chunk[
                        source_start:source_end
                    ]
                if record.end <= chunk_end:
                    range_index += 1
                else:
                    break
            payload_cursor = chunk_end
            last_completed, last_time = _notify_progress(
                progress_callback,
                completed=8 + header_size + payload_cursor,
                total=file_size,
                started=started,
                last_completed=last_completed,
                last_time=last_time,
            )

        if range_index != len(selected_by_range):
            raise ValueError("selected tensor range was not fully consumed")
        if os.read(fd, 1):
            raise ValueError("safetensors file grew while being read")
        final_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(final_stat.st_mode)
            or (final_stat.st_dev, final_stat.st_ino)
            != (initial_stat.st_dev, initial_stat.st_ino)
            or final_stat.st_size != file_size
            or payload_cursor + 8 + header_size != file_size
        ):
            raise ValueError("safetensors file identity or size changed during read")
        consumed_sha256 = hasher.hexdigest()
        if consumed_sha256 != expected_sha256:
            raise ValueError(
                f"safetensors digest mismatch: expected {expected_sha256}, "
                f"consumed {consumed_sha256}"
            )

        if sys.byteorder != "little":
            raise RuntimeError("big-endian hosts are unsupported for verified F32 tensors")
        _notify_progress(
            progress_callback,
            completed=file_size,
            total=file_size,
            started=started,
            last_completed=last_completed,
            last_time=last_time,
            force=True,
        )
        import torch

        tensors: dict[str, Any] = {}
        for state_name, record in selected.items():
            # Release each source buffer as soon as its detached tensor exists.
            # This keeps peak conversion memory to the selected byte total plus
            # one largest tensor copy, rather than retaining two full states.
            data = selected_buffers.pop(state_name)
            tensor = torch.frombuffer(data, dtype=torch.float32).reshape(record.shape).clone()
            tensors[state_name] = tensor
            del data
        ignored_serialized = json.dumps(
            list(ignored_names), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        return VerifiedTensorState(
            tensors=tensors,
            sha256=consumed_sha256,
            file_size=file_size,
            header_size=header_size,
            source_identity=(initial_stat.st_dev, initial_stat.st_ino, initial_stat.st_size),
            selected_prefix=selected_prefix,
            metadata=metadata,
            ignored_key_count=len(ignored_names),
            ignored_keys_sorted_sha256=hashlib.sha256(ignored_serialized).hexdigest(),
        )
    finally:
        selected_buffers.clear()
        os.close(fd)


def read_verified_bytes_file(
    path: str | os.PathLike[str],
    *,
    expected_sha256: str,
    maximum_bytes: int,
    progress_callback: Any = None,
    return_identity: bool = False,
) -> bytes | tuple[bytes, tuple[int, int, int]]:
    """Read a bounded small file once and return exactly the bytes we hashed."""
    if type(expected_sha256) is not str or _SHA256_RE.fullmatch(expected_sha256) is None:
        raise ValueError("expected_sha256 must be 64 lowercase hexadecimal characters")
    if type(maximum_bytes) is not int or maximum_bytes < 0:
        raise ValueError("maximum_bytes must be a non-negative integer")
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("path must be str or os.PathLike")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable")
    if type(return_identity) is not bool:
        raise TypeError("return_identity must be bool")
    from .m2_whisper_contract import _open_verified_regular_fd

    fd, initial_stat = _open_verified_regular_fd(os.fspath(path))
    try:
        size = initial_stat.st_size
        if type(size) is not int or size < 0 or size > maximum_bytes:
            raise ValueError("verified byte file exceeds its size bound")
        started = time.monotonic()
        last_completed = 0
        last_time = started
        last_completed, last_time = _notify_progress(
            progress_callback,
            completed=0,
            total=size,
            started=started,
            last_completed=last_completed,
            last_time=last_time,
            force=True,
        )
        data = bytearray(size)
        offset = 0
        while offset < size:
            chunk = os.read(fd, min(8 * 1024**2, size - offset))
            if not chunk:
                raise ValueError("early EOF while reading verified byte file")
            end = offset + len(chunk)
            data[offset:end] = chunk
            offset = end
            last_completed, last_time = _notify_progress(
                progress_callback,
                completed=offset,
                total=size,
                started=started,
                last_completed=last_completed,
                last_time=last_time,
            )
        _notify_progress(
            progress_callback,
            completed=size,
            total=size,
            started=started,
            last_completed=last_completed,
            last_time=last_time,
            force=True,
        )
        if os.read(fd, 1):
            raise ValueError("verified byte file grew while being read")
        final_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(final_stat.st_mode)
            or (final_stat.st_dev, final_stat.st_ino)
            != (initial_stat.st_dev, initial_stat.st_ino)
            or final_stat.st_size != size
        ):
            raise ValueError("verified byte file identity or size changed during read")
        actual_sha256 = hashlib.sha256(data).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"verified byte file digest mismatch: expected {expected_sha256}, "
                f"consumed {actual_sha256}"
            )
        result = bytes(data)
        if return_identity:
            return result, (initial_stat.st_dev, initial_stat.st_ino, size)
        return result
    finally:
        os.close(fd)


def initial_encoder_state_from_snapshot(
    verified_config: Any,
    model_path: str | os.PathLike[str],
    attn_implementation: str,
    *,
    progress_callback: Any = None,
) -> SnapshotEncoderState:
    """Initialize a Whisper encoder from the pinned snapshot via the B6 reader."""
    from .m2_whisper_contract import (
        SNAPSHOT_PREFIX_CANDIDATES,
        WHISPER_SNAPSHOT_CONFIG_SHA256,
        WHISPER_SNAPSHOT_MODEL_SHA256,
        VerifiedWhisperConfig,
        build_whisper_encoder,
        encoder_state_schema,
    )

    if not isinstance(verified_config, VerifiedWhisperConfig):
        raise TypeError("verified_config must be VerifiedWhisperConfig")
    if (
        type(verified_config.sha256) is not str
        or verified_config.sha256 != WHISPER_SNAPSHOT_CONFIG_SHA256
        or hashlib.sha256(verified_config.config_bytes).hexdigest()
        != WHISPER_SNAPSHOT_CONFIG_SHA256
    ):
        raise ValueError("verified config does not match the pinned Whisper snapshot")
    if not isinstance(model_path, (str, os.PathLike)):
        raise TypeError("model_path must be str or os.PathLike")
    if type(attn_implementation) is not str or attn_implementation not in {"eager", "sdpa"}:
        raise ValueError("attn_implementation must be eager or sdpa")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable")

    # Schema derivation constructs only the encoder shell. Snapshot tensor
    # bytes are not consumed or materialized until its expected SHA passes.
    encoder = build_whisper_encoder(verified_config, attn_implementation)
    schema, schema_sha256 = encoder_state_schema(encoder)
    verified = load_verified_safetensors_state(
        model_path,
        expected_sha256=WHISPER_SNAPSHOT_MODEL_SHA256,
        expected_schema=schema,
        prefix_candidates=SNAPSHOT_PREFIX_CANDIDATES,
        progress_callback=progress_callback,
    )
    missing, unexpected = encoder.load_state_dict(verified.tensors, strict=True)
    if missing or unexpected:
        raise ValueError(f"snapshot encoder strict-load mismatch: {missing=}, {unexpected=}")
    import torch

    encoder_state = encoder.state_dict()
    for key, tensor in verified.tensors.items():
        if not torch.equal(encoder_state[key], tensor):
            raise ValueError(f"snapshot encoder bitwise round-trip failed: {key!r}")
    if getattr(encoder.config, "apply_spec_augment", None) is not False:
        raise ValueError("snapshot encoder config must set apply_spec_augment=False")

    import safetensors
    import transformers

    record = {
        "snapshot_config_sha256": verified_config.sha256,
        "snapshot_model_sha256": verified.sha256,
        "snapshot_model_file_size": verified.file_size,
        "snapshot_model_header_size": verified.header_size,
        "snapshot_model_identity_dev_ino_size": list(verified.source_identity),
        "selected_prefix": verified.selected_prefix,
        "encoder_key_count": len(schema),
        "ignored_key_count": verified.ignored_key_count,
        "ignored_keys_sorted_sha256": verified.ignored_keys_sorted_sha256,
        "encoder_state_schema_sha256": schema_sha256,
        "attn_implementation": attn_implementation,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "safetensors_version": safetensors.__version__,
    }
    return SnapshotEncoderState(encoder_state, record)


def _write_all(writer: Any, chunk: bytes) -> None:
    view = memoryview(chunk)
    offset = 0
    while offset < len(view):
        written = writer.write(view[offset:])
        if type(written) is not int or written <= 0:
            raise OSError("verified stream destination made no write progress")
        offset += written


def copy_verified_regular_file(
    path: str | os.PathLike[str],
    writer: Any,
    *,
    expected_sha256: str,
    maximum_bytes: int = MAX_INPUT_FILE_BYTES,
    progress_callback: Any = None,
) -> tuple[str, int]:
    """Hash and tee the same single-FD byte stream into a caller-owned sink.

    The caller must write into a temporary artifact and publish it only after
    this function returns successfully. This helper never owns or publishes
    the destination artifact.
    """
    if type(expected_sha256) is not str or _SHA256_RE.fullmatch(expected_sha256) is None:
        raise ValueError("expected_sha256 must be 64 lowercase hexadecimal characters")
    if type(maximum_bytes) is not int or maximum_bytes < 0:
        raise ValueError("maximum_bytes must be a non-negative integer")
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("path must be str or os.PathLike")
    if not callable(getattr(writer, "write", None)):
        raise TypeError("writer must provide write(bytes)")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable")

    from .m2_whisper_contract import _open_verified_regular_fd

    fd, initial_stat = _open_verified_regular_fd(os.fspath(path))
    try:
        size = initial_stat.st_size
        if type(size) is not int or size < 0 or size > maximum_bytes:
            raise ValueError("verified source exceeds its size bound")
        hasher = hashlib.sha256()
        started = time.monotonic()
        last_completed = 0
        last_time = started
        last_completed, last_time = _notify_progress(
            progress_callback,
            completed=0,
            total=size,
            started=started,
            last_completed=last_completed,
            last_time=last_time,
            force=True,
        )
        completed = 0
        while completed < size:
            chunk = os.read(fd, min(STREAM_CHUNK_BYTES, size - completed))
            if not chunk:
                raise ValueError("short read while copying verified source")
            hasher.update(chunk)
            _write_all(writer, chunk)
            completed += len(chunk)
            last_completed, last_time = _notify_progress(
                progress_callback,
                completed=completed,
                total=size,
                started=started,
                last_completed=last_completed,
                last_time=last_time,
            )
        if os.read(fd, 1):
            raise ValueError("verified source grew while being copied")
        final_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(final_stat.st_mode)
            or (final_stat.st_dev, final_stat.st_ino)
            != (initial_stat.st_dev, initial_stat.st_ino)
            or final_stat.st_size != size
        ):
            raise ValueError("verified source identity or size changed while copying")
        actual_sha256 = hasher.hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"verified source digest mismatch: expected {expected_sha256}, "
                f"consumed {actual_sha256}"
            )
        _notify_progress(
            progress_callback,
            completed=size,
            total=size,
            started=started,
            last_completed=last_completed,
            last_time=last_time,
            force=True,
        )
        return actual_sha256, size
    finally:
        os.close(fd)


def _hash_regular_file(path: str | os.PathLike[str]) -> tuple[str, int]:
    from .m2_whisper_contract import _open_verified_regular_fd

    fd, initial_stat = _open_verified_regular_fd(path)
    try:
        size = initial_stat.st_size
        if type(size) is not int or size < 0 or size > MAX_INPUT_FILE_BYTES:
            raise ValueError("checkpoint payload size is outside the accepted bounds")
        hasher = hashlib.sha256()
        consumed = 0
        while consumed < size:
            chunk = os.read(fd, min(STREAM_CHUNK_BYTES, size - consumed))
            if not chunk:
                raise ValueError("short read while hashing checkpoint payload")
            hasher.update(chunk)
            consumed += len(chunk)
        if os.read(fd, 1):
            raise ValueError("checkpoint payload grew while being hashed")
        final_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(final_stat.st_mode)
            or (final_stat.st_dev, final_stat.st_ino)
            != (initial_stat.st_dev, initial_stat.st_ino)
            or final_stat.st_size != size
        ):
            raise ValueError("checkpoint payload identity/size changed while hashing")
        return hasher.hexdigest(), size
    finally:
        os.close(fd)


class CheckpointFsOps:
    """Injectable syscall boundary for atomic checkpoint directory publish."""

    def mkdir(self, path: str, mode: int = 0o755) -> None:
        os.mkdir(path, mode)

    def open_dir_fd(self, path: str) -> int:
        flags = os.O_RDONLY
        if not hasattr(os, "O_DIRECTORY"):
            raise OSError(errno.ENOTSUP, "O_DIRECTORY is unavailable")
        flags |= os.O_DIRECTORY
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        return os.open(path, flags)

    def open_lock_fd(self, path: str) -> int:
        required = ("O_CLOEXEC", "O_NOFOLLOW")
        if any(not hasattr(os, name) for name in required):
            raise OSError(errno.ENOTSUP, "required safe lock-open flags are unavailable")
        return os.open(
            path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600,
        )

    def lock_exclusive_nonblocking(self, fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def fstat(self, fd: int) -> os.stat_result:
        return os.fstat(fd)

    def rename(self, source: str, destination: str) -> None:
        os.rename(source, destination)

    def fsync(self, fd: int) -> None:
        os.fsync(fd)

    def lstat(self, path: str) -> os.stat_result:
        return os.lstat(path)

    def renameat2_noreplace(self, source: str, destination: str) -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS), destination)
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
        result = renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1)
        if result != 0:
            error_number = ctypes.get_errno()
            raise OSError(error_number, os.strerror(error_number), destination)


def _write_fsynced_new_file(path: str, payload: bytes) -> None:
    with open(path, "xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _state_schema_sha256_from_mapping(state: Mapping[str, Any]) -> str:
    if not isinstance(state, Mapping) or not state:
        raise ValueError("state mapping must be non-empty")
    entries: dict[str, list[Any]] = {}
    for key, tensor in state.items():
        if type(key) is not str or not key or not hasattr(tensor, "shape"):
            raise ValueError("state mapping must contain named tensors")
        shape = list(tensor.shape)
        if any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError(f"invalid state tensor shape: {key!r}")
        entries[key] = [shape, "F32"]
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _publish_checkpoint_dir_impl(
    checkpoints_dir: str | os.PathLike[str],
    *,
    run_id: str,
    epoch: int,
    window: str,
    step: int,
    attn_implementation: str,
    config_sha256: str,
    encoder_state_schema_sha256: str,
    encoder_state: Mapping[str, Any],
    head_state: Mapping[str, Any],
    versions: Mapping[str, str],
    status_callback: Any,
    fs_ops: CheckpointFsOps | Any | None = None,
    publish_lock_fd: int | None = None,
    publish_lock_identity: tuple[int, int] | None = None,
    publish_lock_path: str | None = None,
    model_revision: str = "973afd24965f72e36ca33b3055d56a652f456b4d",
    metadata_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write and commit one epoch directory while caller holds its lock.

    A committed ``epochN`` is never removed or replaced. Incomplete temporary
    directories are intentionally preserved for read-only reconciliation.
    """
    if not isinstance(checkpoints_dir, (str, os.PathLike)):
        raise TypeError("checkpoints_dir must be str or os.PathLike")
    if type(run_id) is not str or not run_id:
        raise ValueError("run_id must be a non-empty string")
    if type(epoch) is not int or epoch < 1 or type(step) is not int or step < 1:
        raise ValueError("epoch and step must be positive integers")
    if window not in {"A", "B"}:
        raise ValueError("window must be A or B")
    if model_revision not in {
        "973afd24965f72e36ca33b3055d56a652f456b4d",
        "abdf7c39ab9d0397620ccaea8974cc764cd0953e",
    }:
        raise ValueError("unsupported pinned Whisper checkpoint model revision")
    if attn_implementation not in {"eager", "sdpa"}:
        raise ValueError("attn_implementation must be eager or sdpa")
    if not _SHA256_RE.fullmatch(config_sha256) or not _SHA256_RE.fullmatch(
        encoder_state_schema_sha256
    ):
        raise ValueError("config/schema digests must be lowercase SHA-256")
    if not isinstance(versions, Mapping):
        raise TypeError("versions must map transformers/torch/safetensors strings")
    if set(versions) != {"transformers", "torch", "safetensors"} or any(
        not isinstance(value, str) or not value for value in versions.values()
    ):
        raise ValueError("versions must contain exactly three non-empty version strings")
    versions = {name: str(value) for name, value in versions.items()}
    if not callable(status_callback):
        raise TypeError("status_callback is required and must be callable")
    actual_schema_sha256 = _state_schema_sha256_from_mapping(encoder_state)
    if actual_schema_sha256 != encoder_state_schema_sha256:
        raise ValueError(
            "encoder_state_schema_sha256 does not match the supplied encoder tensors"
        )
    if not isinstance(head_state, Mapping) or set(head_state) != {"weight", "bias"}:
        raise ValueError("head state must contain exactly weight and bias")
    head_weight = head_state["weight"]
    head_bias = head_state["bias"]
    if (
        not hasattr(head_weight, "shape")
        or not hasattr(head_bias, "shape")
        or len(head_weight.shape) != 2
        or head_weight.shape[0] != 1
        or tuple(head_bias.shape) != (1,)
        or head_weight.shape[1] <= 0
    ):
        raise ValueError("head state must have shapes (1,d_model) and (1,)")
    ops = fs_ops if fs_ops is not None else CheckpointFsOps()
    parent = os.fspath(checkpoints_dir)
    final_path = os.path.join(parent, f"epoch{epoch}")
    temporary_path = os.path.join(
        parent, f".epoch{epoch}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    )

    try:
        ops.lstat(final_path)
    except FileNotFoundError:
        pass
    else:
        status_callback({
            "event": "failed_checkpoint_target_exists",
            "epoch": epoch,
            "target": final_path,
        })
        raise FileExistsError(final_path)

    try:
        ops.mkdir(temporary_path, 0o755)
        from safetensors.torch import save_file
        import torch

        def cpu_f32_state(state: Mapping[str, Any]) -> dict[str, Any]:
            if not isinstance(state, Mapping) or not state:
                raise ValueError("checkpoint state must be a non-empty mapping")
            normalized: dict[str, Any] = {}
            for key, tensor in state.items():
                if type(key) is not str or not key or not isinstance(tensor, torch.Tensor):
                    raise ValueError("checkpoint state keys/tensors are invalid")
                if tensor.layout != torch.strided:
                    raise ValueError(f"checkpoint tensor must be strided: {key!r}")
                normalized[key] = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
            return normalized

        encoder_meta = {
            "format": "pt",
            "m2_payload": "whisper_encoder",
            "window": window,
            "attn_implementation": attn_implementation,
            "model_revision": model_revision,
        }
        head_meta = {
            "format": "pt",
            "m2_payload": "whisper_head",
            "window": window,
            "d_model": str(int(head_state["weight"].shape[-1])),
        }
        save_file(
            cpu_f32_state(encoder_state),
            os.path.join(temporary_path, "encoder.safetensors"),
            metadata=encoder_meta,
        )
        encoder_sha256, encoder_size = _hash_regular_file(
            os.path.join(temporary_path, "encoder.safetensors")
        )
        save_file(
            cpu_f32_state(head_state),
            os.path.join(temporary_path, "head.safetensors"),
            metadata=head_meta,
        )
        head_sha256, head_size = _hash_regular_file(os.path.join(temporary_path, "head.safetensors"))
        for filename in ("encoder.safetensors", "head.safetensors"):
            fd = os.open(os.path.join(temporary_path, filename), os.O_RDWR)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

        from .m2_whisper_contract import TRAIN_SPLIT_MANIFEST_SHA256

        if metadata_override is None:
            metadata = {
                "format": "m2_whisper_ckpt_dir_v1",
                "run_id": run_id,
                "epoch": epoch,
                "window": window,
                "step": step,
                "split_manifest_sha256": TRAIN_SPLIT_MANIFEST_SHA256,
                "attn_implementation": attn_implementation,
                "encoder_sha256": encoder_sha256,
                "head_sha256": head_sha256,
                "transformers_version": versions["transformers"],
                "safetensors_version": versions["safetensors"],
                "torch_version": versions["torch"],
                "config_sha256": config_sha256,
                "encoder_state_schema_sha256": encoder_state_schema_sha256,
            }
        else:
            from .m2_whisper_contract import WHISPER_MEDIUM_TRAINING_SOURCE_FIELDS

            expected_meta_fields = WHISPER_MEDIUM_TRAINING_SOURCE_FIELDS - {
                "epoch_checkpoint_meta_sha256", "epoch_encoder_sha256", "epoch_head_sha256",
            }
            if set(metadata_override) != expected_meta_fields:
                raise ValueError("medium checkpoint metadata inputs differ from the fixed source fields")
            metadata = dict(metadata_override)
            if (metadata.get("run_id") != run_id or metadata.get("epoch") != epoch
                    or metadata.get("medium_model_revision") != model_revision
                    or metadata.get("medium_config_sha256") != config_sha256
                    or metadata.get("gradient_checkpointing") not in (True, False)):
                raise ValueError("medium checkpoint metadata identity/payload binding mismatch")
            metadata["epoch_encoder_sha256"] = encoder_sha256
            metadata["epoch_head_sha256"] = head_sha256
        metadata_bytes = (json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        _write_fsynced_new_file(os.path.join(temporary_path, "checkpoint_meta.json"), metadata_bytes)
        meta_sha256 = hashlib.sha256(metadata_bytes).hexdigest()
        temporary_fd = ops.open_dir_fd(temporary_path)
        try:
            ops.fsync(temporary_fd)
        finally:
            os.close(temporary_fd)

        status_callback({
            "event": "checkpoint_publish_attempt",
            "epoch": epoch,
            "temporary": temporary_path,
            "target": final_path,
            "encoder_sha256": encoder_sha256,
            "head_sha256": head_sha256,
            "meta_sha256": meta_sha256,
        })
        expected_payloads = {
            "encoder.safetensors": encoder_sha256,
            "head.safetensors": head_sha256,
            "checkpoint_meta.json": meta_sha256,
        }
        checkpoint_dir_stat = ops.lstat(parent)
        # Recheck after serialization, still under the publisher lock. This
        # preserves the completed temporary directory if a non-cooperating
        # writer inserted the target while payloads were being produced.
        try:
            ops.lstat(final_path)
        except FileNotFoundError:
            pass
        else:
            status_callback({
                "event": "failed_checkpoint_target_exists",
                "epoch": epoch,
                "target": final_path,
                "temporary_preserved": temporary_path,
            })
            raise FileExistsError(final_path)
        source_stat = ops.lstat(temporary_path)
        if (not stat.S_ISDIR(source_stat.st_mode) or stat.S_ISLNK(source_stat.st_mode)
                or source_stat.st_dev != checkpoint_dir_stat.st_dev):
            raise ValueError("checkpoint temporary source type/device mismatch")
        source_identity = (source_stat.st_dev, source_stat.st_ino)
        publish_mode = "native_renameat2"
        try:
            ops.renameat2_noreplace(temporary_path, final_path)
        except OSError as native_error:
            committed, reconcile = _reconcile_publish_error(
                temporary_path,
                final_path,
                ops=ops,
                source_identity=source_identity,
                expected_payloads=expected_payloads,
                expected_metadata=metadata,
            )
            if committed:
                status_callback({
                    "event": "checkpoint_publish_reconciled",
                    "epoch": epoch,
                    "target": final_path,
                    "errno": native_error.errno,
                    "publish_mode": publish_mode,
                    **reconcile,
                })
            elif native_error.errno in {errno.ENOSYS, errno.EINVAL}:
                checkpoint_parent = os.path.dirname(parent)
                lock_parent = os.path.join(checkpoint_parent, "tmp")
                lock_path = publish_lock_path or os.path.join(
                    lock_parent, f".{os.path.basename(parent)}.publish.lock",
                )
                if (publish_lock_fd is None or publish_lock_identity is None):
                    raise RuntimeError("fallback publish lacks the acquired lock identity")
                for layout_path, label in (
                    (checkpoint_parent, "checkpoint parent"),
                    (lock_parent, "checkpoint lock directory"),
                    (parent, "checkpoint directory"),
                ):
                    layout_stat = ops.lstat(layout_path)
                    if not stat.S_ISDIR(layout_stat.st_mode) or stat.S_ISLNK(layout_stat.st_mode):
                        raise ValueError(f"fallback {label} is no longer a real directory")
                checkpoint_dir_stat = ops.lstat(parent)
                locked_stat = ops.fstat(publish_lock_fd)
                if (not stat.S_ISREG(locked_stat.st_mode)
                        or (locked_stat.st_dev, locked_stat.st_ino) != publish_lock_identity
                        or locked_stat.st_dev != checkpoint_dir_stat.st_dev):
                    raise ValueError("fallback publish lock identity/device changed")
                lock_path_stat = ops.lstat(lock_path)
                if (lock_path_stat.st_dev, lock_path_stat.st_ino) != publish_lock_identity:
                    raise ValueError("fallback publish lock pathname changed")
                try:
                    current_source = ops.lstat(temporary_path)
                except FileNotFoundError:
                    raise native_error
                if ((current_source.st_dev, current_source.st_ino) != source_identity
                        or not stat.S_ISDIR(current_source.st_mode)
                        or stat.S_ISLNK(current_source.st_mode)
                        or current_source.st_dev != checkpoint_dir_stat.st_dev
                        or os.path.normpath(os.path.dirname(temporary_path))
                        != os.path.normpath(os.path.dirname(final_path))):
                    raise ValueError("fallback source identity/parent/device changed") from native_error
                try:
                    ops.lstat(final_path)
                except FileNotFoundError:
                    pass
                else:
                    status_callback({
                        "event": "failed_checkpoint_target_exists",
                        "epoch": epoch,
                        "target": final_path,
                        "errno": native_error.errno,
                        "temporary_preserved": temporary_path,
                        "publish_mode": "fallback_rename",
                    })
                    raise FileExistsError(final_path) from native_error
                publish_mode = "fallback_rename"
                status_callback({
                    "event": "checkpoint_publish_fallback",
                    "epoch": epoch,
                    "target": final_path,
                    "temporary": temporary_path,
                    "native_errno": native_error.errno,
                    "publish_mode": publish_mode,
                })
                # The inode is captured immediately before each rename call.
                fallback_stat = ops.lstat(temporary_path)
                if (not stat.S_ISDIR(fallback_stat.st_mode)
                        or stat.S_ISLNK(fallback_stat.st_mode)
                        or fallback_stat.st_dev != checkpoint_dir_stat.st_dev
                        or (fallback_stat.st_dev, fallback_stat.st_ino) != source_identity):
                    raise ValueError("fallback source changed before rename") from native_error
                fallback_identity = (fallback_stat.st_dev, fallback_stat.st_ino)
                try:
                    ops.rename(temporary_path, final_path)
                except OSError as fallback_error:
                    committed, reconcile = _reconcile_publish_error(
                        temporary_path,
                        final_path,
                        ops=ops,
                        source_identity=fallback_identity,
                        expected_payloads=expected_payloads,
                        expected_metadata=metadata,
                    )
                    if not committed:
                        status_callback({
                            "event": "failed_checkpoint_publish_error",
                            "epoch": epoch,
                            "target": final_path,
                            "errno": fallback_error.errno,
                            "native_errno": native_error.errno,
                            "temporary_preserved": temporary_path,
                            **reconcile,
                        })
                        raise fallback_error
                    status_callback({
                        "event": "checkpoint_publish_reconciled",
                        "epoch": epoch,
                        "target": final_path,
                        "errno": fallback_error.errno,
                        "native_errno": native_error.errno,
                        "publish_mode": publish_mode,
                        **reconcile,
                    })
                    source_identity = fallback_identity
                else:
                    source_identity = fallback_identity
            else:
                status_callback({
                    "event": "failed_checkpoint_publish_error",
                    "epoch": epoch,
                    "target": final_path,
                    "errno": native_error.errno,
                    "temporary_preserved": temporary_path,
                    **reconcile,
                })
                raise
        else:
            # Successful syscall still must prove the exact source directory arrived.
            pass

        try:
            parent_fd = ops.open_dir_fd(parent)
        except OSError as exc:
            status_callback({
                "event": "published_but_durability_unconfirmed",
                "stage": "parent_open",
                "target": final_path,
                "errno": exc.errno,
                "encoder_sha256": encoder_sha256,
                "head_sha256": head_sha256,
                "meta_sha256": meta_sha256,
            })
            raise
        try:
            try:
                ops.fsync(parent_fd)
            except OSError as exc:
                status_callback({
                    "event": "published_but_durability_unconfirmed",
                    "stage": "parent_fsync",
                    "target": final_path,
                    "errno": exc.errno,
                    "encoder_sha256": encoder_sha256,
                    "head_sha256": head_sha256,
                    "meta_sha256": meta_sha256,
                })
                raise
        finally:
            os.close(parent_fd)

        try:
            ops.lstat(temporary_path)
        except FileNotFoundError:
            pass
        else:
            raise ValueError("checkpoint source still exists after successful commit")
        _verify_publish_target(
            final_path,
            ops=ops,
            expected_inode=source_identity,
            expected_payloads=expected_payloads,
            expected_metadata=metadata,
        )

        observed: dict[str, str] = {}
        for filename, expected in (
            ("encoder.safetensors", encoder_sha256),
            ("head.safetensors", head_sha256),
            ("checkpoint_meta.json", meta_sha256),
        ):
            try:
                if filename == "checkpoint_meta.json":
                    raw, _ = _read_checkpoint_json_for_publish(os.path.join(final_path, filename))
                    digest = hashlib.sha256(raw).hexdigest()
                else:
                    digest, _ = _hash_regular_file(os.path.join(final_path, filename))
            except BaseException as exc:
                status_callback({
                    "event": "published_but_verification_failed",
                    "file": filename,
                    "target": final_path,
                    "expected": expected,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
                raise
            observed[filename] = digest
            if digest != expected:
                status_callback({
                    "event": "published_but_verification_failed",
                    "file": filename,
                    "target": final_path,
                    "expected": expected,
                    "observed": digest,
                })
                raise ValueError(f"published checkpoint verification failed: {filename}")

        result = {
            "epoch": epoch,
            "target": final_path,
            "encoder_sha256": encoder_sha256,
            "head_sha256": head_sha256,
            "meta_sha256": meta_sha256,
            "encoder_bytes": encoder_size,
            "head_bytes": head_size,
        }
        status_callback({"event": "checkpoint_published", **result})
        return result
    except BaseException as exc:
        # Do not delete/move the temporary directory or any committed target.
        try:
            status_callback({
                "event": "checkpoint_publish_exception",
                "epoch": epoch,
                "target": final_path,
                "temporary": temporary_path,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
        except BaseException:
            pass
        raise


def _is_missing_path(ops: Any, path: str) -> bool:
    try:
        ops.lstat(path)
        return False
    except FileNotFoundError:
        return True


def _verify_publish_target(
    target: str,
    *,
    ops: Any,
    expected_inode: tuple[int, int],
    expected_payloads: Mapping[str, str],
    expected_metadata: Mapping[str, Any],
) -> dict[str, str]:
    target_stat = ops.lstat(target)
    if not stat.S_ISDIR(target_stat.st_mode) or stat.S_ISLNK(target_stat.st_mode):
        raise ValueError("published target is not a real directory")
    if (target_stat.st_dev, target_stat.st_ino) != expected_inode:
        raise ValueError("published target inode differs from pre-rename source")
    expected_names = set(expected_payloads)
    if set(os.listdir(target)) != expected_names:
        raise ValueError("published checkpoint member set mismatch")
    observed: dict[str, str] = {}
    for filename, expected_sha in expected_payloads.items():
        path = os.path.join(target, filename)
        child_stat = os.lstat(path)
        if not stat.S_ISREG(child_stat.st_mode) or stat.S_ISLNK(child_stat.st_mode):
            raise ValueError(f"published checkpoint member is not a regular file: {filename}")
        if filename == "checkpoint_meta.json":
            raw, actual_metadata = _read_checkpoint_json_for_publish(path)
            digest = hashlib.sha256(raw).hexdigest()
            if actual_metadata != dict(expected_metadata):
                raise ValueError("published checkpoint metadata identity mismatch")
        else:
            digest, _ = _hash_regular_file(path)
        if digest != expected_sha:
            raise ValueError(f"published checkpoint SHA mismatch: {filename}")
        observed[filename] = digest
    return observed


def _reconcile_publish_error(
    source: str,
    target: str,
    *,
    ops: Any,
    source_identity: tuple[int, int],
    expected_payloads: Mapping[str, str],
    expected_metadata: Mapping[str, Any],
) -> tuple[bool, dict[str, Any]]:
    """Accept only a complete rename whose source inode is now at target."""
    try:
        ops.lstat(source)
    except FileNotFoundError:
        source_absent = True
    else:
        source_absent = False
    if not source_absent:
        return False, {"source_absent": False}
    try:
        observed = _verify_publish_target(
            target,
            ops=ops,
            expected_inode=source_identity,
            expected_payloads=expected_payloads,
            expected_metadata=expected_metadata,
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return False, {
            "source_absent": True,
            "verification_error_type": type(exc).__name__,
            "verification_error": str(exc),
        }
    return True, {"source_absent": True, "observed_payloads": observed}


def publish_checkpoint_dir(
    checkpoints_dir: str | os.PathLike[str],
    *,
    run_id: str,
    epoch: int,
    window: str,
    step: int,
    attn_implementation: str,
    config_sha256: str,
    encoder_state_schema_sha256: str,
    encoder_state: Mapping[str, Any],
    head_state: Mapping[str, Any],
    versions: Mapping[str, str],
    status_callback: Any,
    fs_ops: CheckpointFsOps | Any | None = None,
    model_revision: str = "973afd24965f72e36ca33b3055d56a652f456b4d",
    metadata_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize checkpoint publishers and commit without replacing a target."""
    if not isinstance(checkpoints_dir, (str, os.PathLike)):
        raise TypeError("checkpoints_dir must be str or os.PathLike")
    if not callable(status_callback):
        raise TypeError("status_callback is required and must be callable")
    ops = fs_ops if fs_ops is not None else CheckpointFsOps()
    checkpoint_dir = os.path.abspath(os.path.normpath(os.fspath(checkpoints_dir)))
    checkpoint_parent = os.path.dirname(checkpoint_dir)
    checkpoint_basename = os.path.basename(checkpoint_dir)
    if not checkpoint_basename:
        raise ValueError("checkpoint directory must have a non-empty basename")
    lock_parent = os.path.join(checkpoint_parent, "tmp")
    lock_path = os.path.join(lock_parent, f".{checkpoint_basename}.publish.lock")
    context = {"publish_mode": "native_renameat2"}

    def emit(event: Mapping[str, Any]) -> None:
        if event.get("publish_mode") in {"native_renameat2", "fallback_rename"}:
            context["publish_mode"] = str(event["publish_mode"])
        payload = dict(event)
        payload.setdefault("lock_path", lock_path)
        payload.setdefault("publish_mode", context["publish_mode"])
        payload.setdefault("lock_backend_evidence", "same_host_only")
        status_callback(payload)

    lock_fd: int | None = None
    lock_acquired = False
    try:
        for path, label in (
            (checkpoint_parent, "checkpoint parent"),
            (lock_parent, "checkpoint lock directory"),
            (checkpoint_dir, "checkpoint directory"),
        ):
            item_stat = ops.lstat(path)
            if not stat.S_ISDIR(item_stat.st_mode) or stat.S_ISLNK(item_stat.st_mode):
                raise ValueError(f"{label} must be a real, non-symlink directory: {path}")
        checkpoint_stat = ops.lstat(checkpoint_dir)
        lock_fd = ops.open_lock_fd(lock_path)
        lock_stat = ops.fstat(lock_fd)
        if not stat.S_ISREG(lock_stat.st_mode) or stat.S_ISLNK(lock_stat.st_mode):
            raise ValueError("checkpoint publish lock must be a regular non-symlink file")
        if lock_stat.st_dev != checkpoint_stat.st_dev:
            raise ValueError("checkpoint publish lock is on a different device")
        lock_path_stat = ops.lstat(lock_path)
        if (lock_path_stat.st_dev, lock_path_stat.st_ino) != (lock_stat.st_dev, lock_stat.st_ino):
            raise ValueError("checkpoint publish lock path changed while opening")
        ops.lock_exclusive_nonblocking(lock_fd)
        lock_acquired = True
        emit({
            "event": "checkpoint_publish_lock_acquired",
            "lock_path": lock_path,
            "lock_backend_evidence": "same_host_only",
        })
        return _publish_checkpoint_dir_impl(
            checkpoint_dir,
            run_id=run_id,
            epoch=epoch,
            window=window,
            step=step,
            attn_implementation=attn_implementation,
            config_sha256=config_sha256,
            encoder_state_schema_sha256=encoder_state_schema_sha256,
            encoder_state=encoder_state,
            head_state=head_state,
            versions=versions,
            status_callback=emit,
            fs_ops=ops,
            publish_lock_fd=lock_fd,
            publish_lock_identity=(lock_stat.st_dev, lock_stat.st_ino),
            publish_lock_path=lock_path,
            model_revision=model_revision,
            metadata_override=metadata_override,
        )
    except BaseException as exc:
        try:
            emit({
                "event": "failed_checkpoint_lock" if not lock_acquired else "checkpoint_publish_exception",
                "lock_path": lock_path,
                "errno": getattr(exc, "errno", None),
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
        except BaseException:
            pass
        raise
    finally:
        if lock_fd is not None:
            os.close(lock_fd)


def _read_checkpoint_json_for_publish(path: str) -> tuple[bytes, dict[str, Any]]:
    """Local alias keeps post-commit verification on the same bounded JSON path."""
    from .m2_whisper_contract import _read_checkpoint_meta

    return _read_checkpoint_meta(path)
