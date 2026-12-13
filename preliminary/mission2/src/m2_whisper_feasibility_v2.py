"""Training-only cost benchmark for an audio-only M2 Whisper encoder.

No organizer Validation input is accepted. The seal path reads only the
permitted M2 timing fields and speaker targets; internal-valid timing fields
are read only to estimate data-loader cost. The module never computes or
reports classification accuracy.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import wave
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
TASK_PATH = ROOT / "handoff/task_m2_whisper_small_feasibility_20260923_v2.md"
PROPOSAL_PATH = ROOT / "handoff/proposal_m2_whisper_small_role_classifier_20260923_v4.md"
CLAUDE_REVIEW_PATH = ROOT / "handoff/m2_whisper_feasibility_v2_claude_review.md"
CODEX_INDEPENDENT_REVIEW_PATH = ROOT / "handoff/m2_whisper_feasibility_v2_codex_independent_review.md"
SPLIT_SHA256 = "4d22abc7ba651daf4a911c2bc93df3f4ba832dcc6f8f74835bee2374782044d0"
TASK_SHA256 = "3dd13c09a5bf98ec3a84a4033228465649f91c9cc1ef512620f04334cb12f3f2"
PROPOSAL_SHA256 = "27a3a1a763f9bf9027a5e074dbebe5f447142cc79a4b73b05b90e18d75c71211"
M1_WHISPER_PROTOCOL_SHA256 = "184735225304fc842f2aeb9db36e44946e769822a1137e22527b421b287c9f59"
MODEL_SOURCE = "openai/whisper-small"
MODEL_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
SAMPLE_RATE_8K = 8_000
SAMPLE_RATE_16K = 16_000
SAMPLES_PER_MS_8K = 8
ENCODER_FRAME_SAMPLES_16K = 320
N_BINS = 10
SAMPLE_PER_BIN = 200
SELECTION_SEED = 20260923
M2_WHISPER_DEPLOYMENT_BATCH_SIZE = 16
TRAIN_EFFECTIVE_BATCH_SIZE = 16
FIXED_DECISION_THRESHOLD = 0.5
WINDOW_SAMPLES = {"A": 480_000, "B": 128_000}
WINDOW_SECONDS = {"A": 30, "B": 8}
EXPECTED_TRAIN_CALLS = 23_360
EXPECTED_TRAIN_ROWS = 711_467
EXPECTED_VALID_ROWS = 177_891
EXPECTED_DUPLICATE_GROUPS = 3
EXPECTED_DUPLICATE_ROWS = 6
EXPECTED_MAX_DURATION_MS = 24_172
MAX_DURATION_MS = 30_000
MAX_TRAIN_SECONDS = 16 * 60 * 60
MAX_VALIDATION_INFER_SECONDS = 3 * 60 * 60
MAX_RESERVED_BYTES = 32 * (1 << 30)
MAX_CONCURRENT_TASKS = 3
PREFLIGHT_MIN_AVAILABLE_GIB = 8
PREFLIGHT_MAX_LOAD_PER_CORE = 0.8


class PreconditionError(ValueError):
    """Raised before publishing artifacts when a sealed data contract fails."""


class ArtifactError(ValueError):
    """Raised when a write-once artifact or its provenance is invalid."""


@dataclass(frozen=True, slots=True)
class Row:
    call_id: str
    start_ms: int
    end_ms: int
    speaker: int
    bin_id: int = -1

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.call_id, self.start_ms, self.end_ms)


@dataclass(frozen=True, slots=True)
class Span:
    call_id: str
    start_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True, slots=True)
class SealExpectations:
    train_calls: int = EXPECTED_TRAIN_CALLS
    train_rows: int = EXPECTED_TRAIN_ROWS
    nonpositive_rows: int = 0
    over_30s_rows: int = 0
    max_duration_ms: int = EXPECTED_MAX_DURATION_MS
    duplicate_groups: int = EXPECTED_DUPLICATE_GROUPS
    duplicate_rows: int = EXPECTED_DUPLICATE_ROWS
    valid_rows: int = EXPECTED_VALID_ROWS


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_selection_bytes(rows: Sequence[Row]) -> bytes:
    """Speaker-free, order-stable selection identity serialization."""
    payload = [[row.call_id, row.start_ms, row.end_ms, row.bin_id] for row in rows]
    return canonical_json_bytes(payload)


def canonical_rows_jsonl(rows: Sequence[Row]) -> bytes:
    lines = []
    for row in rows:
        item = {
            "call_id": row.call_id,
            "startAt": row.start_ms,
            "endAt": row.end_ms,
            "duration_ms": row.duration_ms,
            "bin": row.bin_id,
            "speaker": row.speaker,
        }
        lines.append(canonical_json_bytes(item))
    return b"".join(line + b"\n" for line in lines)


def sort_key(key_or_row: tuple[str, int, int] | Row) -> tuple[bytes, int, int]:
    if isinstance(key_or_row, Row):
        call_id, start_ms, end_ms = key_or_row.key
    else:
        call_id, start_ms, end_ms = key_or_row
    return (call_id.encode("utf-8"), int(start_ms), int(end_ms))


def key_json(key: tuple[str, int, int]) -> list[Any]:
    return [key[0], int(key[1]), int(key[2])]


def atomic_write(path: Path, data: bytes, *, write_once: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if write_once and path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temp.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if write_once and path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def atomic_json(path: Path, value: Any, *, write_once: bool = False) -> None:
    atomic_write(path, canonical_json_bytes(value) + b"\n", write_once=write_once)


def sidecar_bytes(path: Path, digest: str) -> bytes:
    return f"{digest}  {path.name}\n".encode("utf-8")


def verify_sidecar(path: Path) -> str:
    sidecar = Path(f"{path}.sha256")
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"missing file or SHA sidecar: {path}")
    digest = sha256_file(path)
    fields = sidecar.read_text(encoding="utf-8").split()
    if fields != [digest, path.name]:
        raise ArtifactError(f"SHA sidecar mismatch: {path}")
    return digest


def verify_expected_code_hashes(expected: Sequence[str]) -> dict[str, str]:
    if len(expected) != 2:
        raise ValueError("exactly two expected SHA-256 values are required")
    source = ROOT / "src/m2_whisper_feasibility_v2.py"
    tests = ROOT / "src/test_m2_whisper_feasibility_v2.py"
    actual = {source.name: sha256_file(source), tests.name: sha256_file(tests)}
    if list(expected) != [actual[source.name], actual[tests.name]]:
        raise ArtifactError("source/test SHA differs from --expected_code_sha256")
    if not TASK_PATH.is_file() or sha256_file(TASK_PATH) != TASK_SHA256:
        raise ArtifactError("Round 2 task SHA differs from reviewed v2 task")
    if not PROPOSAL_PATH.is_file() or sha256_file(PROPOSAL_PATH) != PROPOSAL_SHA256:
        raise ArtifactError("Round 1 proposal SHA differs from reviewed v4 proposal")
    verify_review_attestation(actual)
    return actual


def verify_review_attestation(code_hashes: dict[str, str]) -> dict[str, str]:
    """Require a passing exact-SHA Claude review or the authorized Opus-limit Codex review."""
    if CLAUDE_REVIEW_PATH.is_file():
        review_path = CLAUDE_REVIEW_PATH
        review_type = "claude_opus_5_5_low"
    elif CODEX_INDEPENDENT_REVIEW_PATH.is_file():
        review_path = CODEX_INDEPENDENT_REVIEW_PATH
        review_type = "codex_independent_after_opus_limit"
    else:
        raise ArtifactError("exact-SHA Claude review or authorized Codex independent review is missing")
    review = review_path.read_text(encoding="utf-8")
    required_lines = {
        "Verdict: 진행",
        f"Harness SHA-256: {code_hashes['m2_whisper_feasibility_v2.py']}",
        f"Tests SHA-256: {code_hashes['test_m2_whisper_feasibility_v2.py']}",
        f"Task SHA-256: {TASK_SHA256}",
        f"Proposal SHA-256: {PROPOSAL_SHA256}",
    }
    actual_lines = {line.strip() for line in review.splitlines()}
    missing = sorted(required_lines - actual_lines)
    if review_type == "codex_independent_after_opus_limit":
        required_codex_lines = {
            "Reviewer: Codex independent review",
            "Trigger: Claude Code Opus 5.5 low session limit",
        }
        missing.extend(sorted(required_codex_lines - actual_lines))
    if missing:
        raise ArtifactError(f"review attestation does not attest current code/design SHAs and 진행: {missing}")
    return {
        "path": review_path.name,
        "type": review_type,
        "sha256": sha256_file(review_path),
    }


def benchmark_contract_manifest() -> dict[str, Any]:
    """Explicitly serialize the fixed preprocessing, optimizer, timing, and gate recipe."""
    windows = {
        option: {
            "window_samples_16k": WINDOW_SAMPLES[option],
            "window_seconds": WINDOW_SECONDS[option],
            "mel_frames": WINDOW_SAMPLES[option] // 160,
            "encoder_frames": WINDOW_SAMPLES[option] // ENCODER_FRAME_SAMPLES_16K,
            "valid_frame_hop_samples_16k": ENCODER_FRAME_SAMPLES_16K,
            "tail_policy": "zero-pad; n_valid=ceil(real_samples/320), minimum 1",
            "pooling": "concatenate each row's valid frames across windows, then mean",
        }
        for option in ("A", "B")
    }
    return {
        "audio": {
            "input_sample_rate": SAMPLE_RATE_8K,
            "input_channels": 1,
            "input_sample_width_bytes": 2,
            "crop_bounds": "[int(startAt*8), int(endAt*8)) at 8 kHz",
            "resample": "scipy.signal.resample_poly(up=2, down=1, window=('kaiser',5.0))",
            "feature_sample_rate": SAMPLE_RATE_16K,
            "feature_size": 80,
            "window_options": windows,
        },
        "batches": {
            "deployment_inference_rows": M2_WHISPER_DEPLOYMENT_BATCH_SIZE,
            "training_effective_rows": TRAIN_EFFECTIVE_BATCH_SIZE,
            "training_policies": {
                "P16": {"microbatch_rows": 16, "gradient_accumulation_steps": 1},
                "P8": {"microbatch_rows": 8, "gradient_accumulation_steps": 2},
            },
        },
        "optimizer": {
            "name": "AdamW",
            "learning_rate": 1e-5,
            "weight_decay": 0.01,
            "loss": "binary_cross_entropy_with_logits_sum_divided_by_actual_effective_rows",
            "gradient_clip_norm": 1.0,
            "torch_seed": SELECTION_SEED,
            "training_autocast_dtype": "bfloat16",
            "inference_autocast_dtype": "float16",
            "gradient_checkpointing": False,
        },
        "measurement": {
            "warmup_optimizer_steps_or_inference_batches": 50,
            "measured_rows_per_duration_bin": SAMPLE_PER_BIN,
            "duration_bins": N_BINS,
            "dataloader_workers": 8,
            "pin_memory": True,
            "shuffle": False,
            "synchronize_each_measured_batch": True,
            "end_to_end_timing_includes_audio_read_frontend_dataloader": True,
            "maximum_concurrent_tasks": MAX_CONCURRENT_TASKS,
            "preflight_min_host_available_gib": PREFLIGHT_MIN_AVAILABLE_GIB,
            "preflight_max_load_per_core": PREFLIGHT_MAX_LOAD_PER_CORE,
        },
        "numerics": {
            "cuda_matmul_tf32": False,
            "cudnn_tf32": False,
            "fixed_decision_threshold": FIXED_DECISION_THRESHOLD,
            "threshold_used": False,
        },
        "gates": {
            "G1_training_epoch_max_seconds": MAX_TRAIN_SECONDS,
            "G2_validation_inference_max_seconds": MAX_VALIDATION_INFER_SECONDS,
            "G3_max_memory_reserved_bytes": MAX_RESERVED_BYTES,
            "G4_gpu_canary_required": True,
            "policy_preference": ["P16", "P8"],
        },
    }


def expected_training_preconditions(expectations: SealExpectations) -> dict[str, int]:
    return {
        "train_calls": expectations.train_calls,
        "train_calls_with_rows": expectations.train_calls,
        "train_rows": expectations.train_rows,
        "nonpositive_rows": expectations.nonpositive_rows,
        "over_30s_rows": expectations.over_30s_rows,
        "max_duration_ms": expectations.max_duration_ms,
        "duplicate_groups": expectations.duplicate_groups,
        "duplicate_rows": expectations.duplicate_rows,
    }


def _strict_integer(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PreconditionError(f"{field} must be a JSON integer")
    return int(value)


def load_training_rows(label_path: Path, call_id: str) -> list[Row]:
    """Narrow M2 loader: returns only timing fields and the target speaker."""
    raw = json.loads(label_path.read_text(encoding="utf-8"))
    utterances = raw.get("utterances")
    if not isinstance(utterances, list):
        raise PreconditionError(f"utterances must be a list in {label_path.name}")
    rows = []
    for utterance in utterances:
        if not isinstance(utterance, dict):
            raise PreconditionError(f"utterance must be an object in {label_path.name}")
        start = _strict_integer(utterance.get("startAt"), "startAt")
        end = _strict_integer(utterance.get("endAt"), "endAt")
        speaker = _strict_integer(utterance.get("speaker"), "speaker")
        if speaker not in (0, 1):
            raise PreconditionError(f"speaker outside {{0,1}} in {label_path.name}")
        rows.append(Row(call_id, start, end, speaker))
    return rows


def load_timing_spans(label_path: Path, call_id: str) -> list[Span]:
    """Internal-valid cost census loader; never reads or returns speaker/text."""
    raw = json.loads(label_path.read_text(encoding="utf-8"))
    utterances = raw.get("utterances")
    if not isinstance(utterances, list):
        raise PreconditionError(f"utterances must be a list in {label_path.name}")
    spans = []
    for utterance in utterances:
        if not isinstance(utterance, dict):
            raise PreconditionError(f"utterance must be an object in {label_path.name}")
        start = _strict_integer(utterance.get("startAt"), "startAt")
        end = _strict_integer(utterance.get("endAt"), "endAt")
        spans.append(Span(call_id, start, end))
    return spans


def _check_training_label_directory(
    label_dir: Path, train_ids: Sequence[str], valid_ids: Sequence[str]
) -> dict[str, Path]:
    if any(part.casefold() == "validation" for part in label_dir.parts):
        raise PreconditionError("organizer Validation path is prohibited")
    paths = sorted(label_dir.glob("*.json"), key=lambda p: p.name.encode("utf-8"))
    by_id = {p.stem: p for p in paths}
    if len(by_id) != len(paths):
        raise PreconditionError("duplicate label filename stems")
    expected = set(train_ids) | set(valid_ids)
    if set(by_id) != expected:
        raise PreconditionError("Training label filenames differ from fixed split IDs")
    return by_id


def load_split_manifest(path: Path) -> tuple[list[str], list[str], str]:
    if sha256_file(path) != SPLIT_SHA256:
        raise PreconditionError("split manifest SHA mismatch")
    value = json.loads(path.read_text(encoding="utf-8"))
    train, valid = value.get("train"), value.get("valid")
    if not isinstance(train, list) or not isinstance(valid, list):
        raise PreconditionError("split manifest needs train and valid ID lists")
    if any(not isinstance(item, str) for item in train + valid):
        raise PreconditionError("split IDs must be strings")
    if len(set(train)) != len(train) or len(set(valid)) != len(valid):
        raise PreconditionError("duplicate ID in split manifest")
    if set(train) & set(valid):
        raise PreconditionError("train and internal-valid call IDs overlap")
    if len(train) != EXPECTED_TRAIN_CALLS or len(valid) != 5_840:
        raise PreconditionError("split call counts differ from the fixed manifest contract")
    return sorted(train, key=lambda x: x.encode("utf-8")), sorted(valid, key=lambda x: x.encode("utf-8")), SPLIT_SHA256


def duplicate_interval_counts(rows: Sequence[Row]) -> collections.Counter[tuple[str, int, int]]:
    return collections.Counter(row.key for row in rows)


def compute_duration_bins(
    rows: Sequence[Row], *, n_bins: int = N_BINS
) -> tuple[list[Row], dict[str, Any], dict[tuple[str, int, int], int]]:
    """Assign whole equal-duration groups using only the duration multiset."""
    if not rows:
        raise PreconditionError("cannot bin an empty row population")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    duration_counts = collections.Counter(row.duration_ms for row in rows)
    total = len(rows)
    duration_to_bin: dict[int, int] = {}
    cumulative = 0
    for duration, count in sorted(duration_counts.items()):
        duration_to_bin[duration] = min(n_bins - 1, (n_bins * cumulative) // total)
        cumulative += count
    if cumulative != total:
        raise AssertionError("duration cumulative count mismatch")

    key_counts = duplicate_interval_counts(rows)
    duplicate_keys = {key for key, count in key_counts.items() if count >= 2}
    binned = [replace(row, bin_id=duration_to_bin[row.duration_ms]) for row in rows]
    bins: list[list[int]] = [[] for _ in range(n_bins)]
    duplicate_rows_by_bin = [0] * n_bins
    eligible_rows_by_bin = [0] * n_bins
    for row in binned:
        bins[row.bin_id].append(row.duration_ms)
        if row.key in duplicate_keys:
            duplicate_rows_by_bin[row.bin_id] += 1
        else:
            eligible_rows_by_bin[row.bin_id] += 1
    if any(not values for values in bins):
        raise PreconditionError("duration bin is empty")
    stats = {
        "N_d": [len(values) for values in bins],
        "E_d": eligible_rows_by_bin,
        "N_d_duplicate_rows": duplicate_rows_by_bin,
        "lo_d": [min(values) for values in bins],
        "hi_d": [max(values) for values in bins],
        "median_d": [float(np.median(np.asarray(values, dtype=np.int64))) for values in bins],
    }
    if sum(stats["N_d"]) != total:
        raise AssertionError("duration-bin counts do not sum to population size")
    for index, eligible in enumerate(eligible_rows_by_bin):
        if eligible < 0 or eligible + duplicate_rows_by_bin[index] != stats["N_d"][index]:
            raise AssertionError("duration-bin eligibility count mismatch")
    return binned, stats, key_counts


def validate_training_preconditions(
    rows: Sequence[Row], train_calls: int, expected: SealExpectations = SealExpectations()
) -> dict[str, int]:
    durations = [row.duration_ms for row in rows]
    key_counts = duplicate_interval_counts(rows)
    duplicate_keys = {key for key, count in key_counts.items() if count >= 2}
    duplicate_rows = sum(key_counts[key] for key in duplicate_keys)
    observed = {
        "train_calls": int(train_calls),
        "train_calls_with_rows": len({row.call_id for row in rows}),
        "train_rows": len(rows),
        "nonpositive_rows": sum(duration <= 0 for duration in durations),
        "over_30s_rows": sum(duration > MAX_DURATION_MS for duration in durations),
        "max_duration_ms": max(durations, default=None),
        "duplicate_groups": len(duplicate_keys),
        "duplicate_rows": duplicate_rows,
    }
    expected_map = {
        "train_calls": expected.train_calls,
        "train_calls_with_rows": expected.train_calls,
        "train_rows": expected.train_rows,
        "nonpositive_rows": expected.nonpositive_rows,
        "over_30s_rows": expected.over_30s_rows,
        "max_duration_ms": expected.max_duration_ms,
        "duplicate_groups": expected.duplicate_groups,
        "duplicate_rows": expected.duplicate_rows,
    }
    mismatches = {key: (observed[key], value) for key, value in expected_map.items() if observed[key] != value}
    if mismatches:
        raise PreconditionError(f"Training-train preconditions differ (observed,expected): {mismatches}")
    return observed


def duplicate_key_payload(
    key_counts: collections.Counter[tuple[str, int, int]],
) -> tuple[bytes, list[tuple[str, int, int]]]:
    keys = sorted((key for key, count in key_counts.items() if count >= 2), key=sort_key)
    payload = [[key[0], key[1], key[2], key_counts[key]] for key in keys]
    return canonical_json_bytes(payload) + b"\n", keys


def select_benchmark_rows(
    binned_rows: Sequence[Row],
    key_counts: collections.Counter[tuple[str, int, int]],
    *,
    n_bins: int = N_BINS,
    sample_per_bin: int = SAMPLE_PER_BIN,
    seed: int = SELECTION_SEED,
) -> list[Row]:
    rng = np.random.default_rng(seed)
    duplicate_keys = {key for key, count in key_counts.items() if count >= 2}
    selected: list[Row] = []
    for bin_id in range(n_bins):
        candidates = sorted(
            (row for row in binned_rows if row.bin_id == bin_id and row.key not in duplicate_keys),
            key=sort_key,
        )
        candidate_keys = [row.key for row in candidates]
        if len(set(candidate_keys)) != len(candidate_keys):
            raise PreconditionError("duplicate-free sample candidate keys are not unique")
        if len(candidates) < sample_per_bin:
            raise PreconditionError(f"bin {bin_id} has fewer than {sample_per_bin} eligible rows")
        indices = np.sort(rng.choice(len(candidates), size=sample_per_bin, replace=False))
        selected.extend(candidates[int(index)] for index in indices)
    selected.sort(key=lambda row: (row.bin_id, sort_key(row)))
    if len(selected) != n_bins * sample_per_bin:
        raise AssertionError("selected sample count mismatch")
    if len({row.key for row in selected}) != len(selected):
        raise PreconditionError("selected sample has duplicate interval keys")
    return selected


def assign_duration_bin(duration_ms: int, bin_stats: dict[str, Any]) -> int:
    """Map a duration to the training bin beginning at the greatest lower edge."""
    lows = bin_stats["lo_d"]
    if duration_ms < lows[0]:
        return 0
    found = 0
    for bin_id, low in enumerate(lows):
        if low <= duration_ms:
            found = bin_id
        else:
            break
    return min(N_BINS - 1, found)


def count_internal_valid_bins(
    spans: Sequence[Span], bin_stats: dict[str, Any], expected_rows: int = EXPECTED_VALID_ROWS
) -> list[int]:
    if len(spans) != expected_rows:
        raise PreconditionError(f"internal-valid row count mismatch: {len(spans)} != {expected_rows}")
    if any(span.duration_ms <= 0 for span in spans):
        raise PreconditionError("internal-valid contains a nonpositive duration")
    if any(span.duration_ms > MAX_DURATION_MS for span in spans):
        raise PreconditionError("internal-valid contains a duration above 30 seconds")
    counts = [0] * N_BINS
    for span in spans:
        counts[assign_duration_bin(span.duration_ms, bin_stats)] += 1
    if sum(counts) != expected_rows:
        raise AssertionError("internal-valid duration bins do not sum to row count")
    return counts


def load_snapshot_hash_manifest(protocol_path: Path) -> tuple[dict[str, str], str]:
    digest = verify_sidecar(protocol_path)
    if digest != M1_WHISPER_PROTOCOL_SHA256:
        raise ArtifactError("M1 Whisper protocol SHA is not the pinned source manifest")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("model_source") != MODEL_SOURCE or protocol.get("model_revision") != MODEL_REVISION:
        raise ArtifactError("M1 Whisper source/revision mismatch")
    file_map = protocol.get("snapshot_files_sha256")
    if not isinstance(file_map, dict) or not file_map or any(
        not isinstance(name, str) or not isinstance(value, str) or len(value) != 64
        for name, value in file_map.items()
    ):
        raise ArtifactError("invalid snapshot file SHA map")
    return dict(sorted(file_map.items())), digest


def verify_snapshot_directory(snapshot_dir: Path, expected_files: dict[str, str]) -> None:
    if not snapshot_dir.is_dir():
        raise FileNotFoundError(f"Whisper snapshot directory not found: {snapshot_dir}")
    actual_paths = sorted(
        (path for path in snapshot_dir.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(snapshot_dir).as_posix().encode("utf-8"),
    )
    actual = {path.relative_to(snapshot_dir).as_posix(): sha256_file(path) for path in actual_paths}
    if set(actual) != set(expected_files):
        raise ArtifactError(
            f"snapshot file set mismatch; missing={sorted(set(expected_files)-set(actual))}, "
            f"extra={sorted(set(actual)-set(expected_files))}"
        )
    mismatch = {name: (actual[name], expected_files[name]) for name in expected_files if actual[name] != expected_files[name]}
    if mismatch:
        raise ArtifactError(f"snapshot file SHA mismatch: {mismatch}")


def build_seal_payload(
    rows: Sequence[Row],
    valid_spans: Sequence[Span],
    *,
    train_calls: int,
    snapshot_files: dict[str, str],
    snapshot_manifest_sha256: str,
    code_hashes: dict[str, str],
    review_attestation: dict[str, str] | None = None,
    task_sha256: str = TASK_SHA256,
    proposal_sha256: str = PROPOSAL_SHA256,
    expectations: SealExpectations = SealExpectations(),
) -> tuple[list[Row], dict[str, Any], bytes, bytes]:
    observed = validate_training_preconditions(rows, train_calls, expectations)
    binned, stats, key_counts = compute_duration_bins(rows)
    selected = select_benchmark_rows(binned, key_counts)
    duplicate_bytes, duplicate_keys = duplicate_key_payload(key_counts)
    duplicate_conflicts = sum(
        1
        for key in duplicate_keys
        if len({row.speaker for row in rows if row.key == key}) > 1
    )
    M_d = count_internal_valid_bins(valid_spans, stats, expectations.valid_rows)
    selection_sha = sha256_bytes(canonical_selection_bytes(selected))
    rows_bytes = canonical_rows_jsonl(selected)
    rows_sha = sha256_bytes(rows_bytes)
    duplicate_sha = sha256_bytes(duplicate_bytes)
    protocol = {
        "schema_version": 2,
        "mission": 2,
        "status": "sealed",
        "metric_class": "feasibility_cost_only",
        "official_score": False,
        "accuracy_measured": False,
        "decision_threshold": FIXED_DECISION_THRESHOLD,
        "threshold_used": False,
        "selection_slice": None,
        "judgment_slice": None,
        "split_manifest_sha256": SPLIT_SHA256,
        "task_sha256": task_sha256,
        "proposal_sha256": proposal_sha256,
        "train_call_count": train_calls,
        "train_row_count": len(rows),
        "training_preconditions_expected": expected_training_preconditions(expectations),
        "training_preconditions": observed,
        "benchmark_contract": benchmark_contract_manifest(),
        "duration_bin_rule": "bin(v)=min(9,floor(10*C_lt(v)/N)); C_lt and N count all Training-train rows; equal durations never split",
        "duration_bin_stats": stats,
        "internal_valid_cost_bin_counts_M_d": M_d,
        "internal_valid_use": "startAt/endAt duration counts only; no speaker, audio, inference, or score",
        "selection_seed": SELECTION_SEED,
        "selection_rows_per_bin": SAMPLE_PER_BIN,
        "selection_row_count": len(selected),
        "selection_keys_sha256": selection_sha,
        "rows_sha256": rows_sha,
        "excluded_duplicate_keys_sha256": duplicate_sha,
        "excluded_duplicate_groups": len(duplicate_keys),
        "excluded_duplicate_rows": sum(key_counts[key] for key in duplicate_keys),
        "duplicate_groups_with_label_conflict": duplicate_conflicts,
        "excluded_duplicate_population_handling": "sample only; all original Training-train rows and targets remain in N_d/full-train population",
        "duplicate_cost_estimate": "impute excluded rows at their duration-bin measured seconds-per-row; estimate only",
        "snapshot_source": "outputs/m1_whisper_frozen_probe_protocol_20260921.json",
        "snapshot_source_sha256": snapshot_manifest_sha256,
        "snapshot_files_sha256": snapshot_files,
        "code_sha256": code_hashes,
        "review_attestation": review_attestation or {
            "path": "synthetic_test_review.md", "type": "synthetic_test_only", "sha256": "0" * 64
        },
        "model_source": MODEL_SOURCE,
        "model_revision": MODEL_REVISION,
        "deployment_batch_size": M2_WHISPER_DEPLOYMENT_BATCH_SIZE,
        "training_effective_batch_size": TRAIN_EFFECTIVE_BATCH_SIZE,
        "sample_selection_key": "(call_id filename stem, int startAt, int endAt); no utterance index/order or speaker",
        "note": "Training-train cost benchmark; no Validation distribution is implied",
    }
    return selected, protocol, rows_bytes, duplicate_bytes


def _write_bundle(output_dir: Path, files: dict[str, bytes]) -> None:
    output_dir = output_dir.resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"write-once output directory is not empty: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.stage.", dir=output_dir.parent))
    try:
        for name, data in files.items():
            if Path(name).name != name:
                raise ValueError("bundle file names must be single path components")
            path = stage / name
            atomic_write(path, data, write_once=True)
            atomic_write(Path(f"{path}.sha256"), sidecar_bytes(path, sha256_bytes(data)), write_once=True)
        if output_dir.exists():
            output_dir.rmdir()  # only the previously verified empty directory
        os.replace(stage, output_dir)
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def seal_from_directories(
    *,
    split_manifest: Path,
    training_label_dir: Path,
    snapshot_manifest_protocol: Path,
    output_dir: Path,
    expected_code_sha256: Sequence[str],
    expectations: SealExpectations = SealExpectations(),
) -> dict[str, Any]:
    if any(part.casefold() == "validation" for part in training_label_dir.parts):
        raise PreconditionError("organizer Validation path is prohibited")
    if training_label_dir.name != "TL_서울_구급" or "Training" not in training_label_dir.parts:
        raise PreconditionError("label input must be the AI-Hub Training/TL_서울_구급 directory")
    code_hashes = verify_expected_code_hashes(expected_code_sha256)
    review_attestation = verify_review_attestation(code_hashes)
    if sha256_file(TASK_PATH) != TASK_SHA256 or sha256_file(PROPOSAL_PATH) != PROPOSAL_SHA256:
        raise ArtifactError("reviewed Round1/2 document SHA mismatch")
    train_ids, valid_ids, split_sha = load_split_manifest(split_manifest)
    label_map = _check_training_label_directory(training_label_dir, train_ids, valid_ids)
    snapshot_files, snapshot_manifest_sha = load_snapshot_hash_manifest(snapshot_manifest_protocol)
    train_rows: list[Row] = []
    for call_id in train_ids:
        train_rows.extend(load_training_rows(label_map[call_id], call_id))
    if len(train_ids) != expectations.train_calls:
        raise PreconditionError("train call count differs from expectation")
    observed = validate_training_preconditions(train_rows, len(train_ids), expectations)

    valid_spans: list[Span] = []
    for call_id in valid_ids:
        valid_spans.extend(load_timing_spans(label_map[call_id], call_id))
    selected, protocol, rows_bytes, duplicate_bytes = build_seal_payload(
        train_rows,
        valid_spans,
        train_calls=len(train_ids),
        snapshot_files=snapshot_files,
        snapshot_manifest_sha256=snapshot_manifest_sha,
        code_hashes=code_hashes,
        review_attestation=review_attestation,
        expectations=expectations,
    )
    if protocol["split_manifest_sha256"] != split_sha or protocol["training_preconditions"] != observed:
        raise AssertionError("sealed payload drifted from validated source")
    final_code_hashes = verify_expected_code_hashes(expected_code_sha256)
    if final_code_hashes != code_hashes or verify_review_attestation(final_code_hashes) != review_attestation:
        raise ArtifactError("code or review attestation changed during CPU seal; refusing to publish")
    protocol_bytes = canonical_json_bytes(protocol) + b"\n"
    _write_bundle(
        output_dir,
        {
            "rows.jsonl": rows_bytes,
            "excluded_duplicate_keys.json": duplicate_bytes,
            "protocol.json": protocol_bytes,
        },
    )
    return {
        "status": "sealed",
        "output_dir": str(output_dir.resolve()),
        "protocol_sha256": sha256_bytes(protocol_bytes),
        "rows_sha256": sha256_bytes(rows_bytes),
        "excluded_duplicate_keys_sha256": sha256_bytes(duplicate_bytes),
        "selected_rows": len(selected),
    }


@dataclass(frozen=True, slots=True)
class Window:
    waveform: np.ndarray
    sample_count: int
    valid_frames: int


def crop_wav_8k(path: Path, start_ms: int, end_ms: int) -> np.ndarray:
    """Read only the requested 8-kHz mono int16 interval from a WAV file."""
    if start_ms < 0 or end_ms <= start_ms:
        raise PreconditionError("invalid segment timing")
    with wave.open(str(path), "rb") as handle:
        channels, width, sample_rate = handle.getnchannels(), handle.getsampwidth(), handle.getframerate()
        compression = handle.getcomptype()
        frame_count = handle.getnframes()
        if channels != 1 or width != 2 or sample_rate != SAMPLE_RATE_8K or compression != "NONE":
            raise PreconditionError(
                f"expected uncompressed 8-kHz mono PCM16 WAV; got {sample_rate} Hz, {channels} ch, {width} B"
            )
        start_frame = start_ms * SAMPLES_PER_MS_8K
        end_frame = end_ms * SAMPLES_PER_MS_8K
        if start_frame < 0 or end_frame > frame_count:
            raise PreconditionError("segment crop exceeds WAV bounds")
        handle.setpos(start_frame)
        raw = handle.readframes(end_frame - start_frame)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(samples) != end_ms * 8 - start_ms * 8 or not np.isfinite(samples).all():
        raise PreconditionError("short or non-finite WAV crop")
    return samples


def split_into_windows(waveform_16k: np.ndarray, window_samples: int) -> list[Window]:
    waveform = np.asarray(waveform_16k, dtype=np.float32)
    if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise PreconditionError("resampled crop must be a nonempty finite mono waveform")
    if window_samples <= 0 or window_samples % ENCODER_FRAME_SAMPLES_16K:
        raise ValueError("window length must be a positive multiple of the encoder frame hop")
    frame_count = window_samples // ENCODER_FRAME_SAMPLES_16K
    output: list[Window] = []
    for start in range(0, waveform.size, window_samples):
        tail = waveform[start : start + window_samples]
        valid = min(frame_count, max(1, math.ceil(len(tail) / ENCODER_FRAME_SAMPLES_16K)))
        padded = np.zeros(window_samples, dtype=np.float32)
        padded[: len(tail)] = tail
        output.append(Window(padded, len(tail), valid))
    if sum(item.sample_count for item in output) != waveform.size:
        raise AssertionError("window split lost or duplicated waveform samples")
    return output


def crop_resample_and_window(
    audio_path: Path, start_ms: int, end_ms: int, window_samples: int
) -> list[Window]:
    crop = crop_wav_8k(audio_path, start_ms, end_ms)
    resampled = np.asarray(resample_poly(crop, 2, 1, window=("kaiser", 5.0)), dtype=np.float32)
    if not np.isfinite(resampled).all():
        raise PreconditionError("resampler produced non-finite values")
    return split_into_windows(resampled, window_samples)


def make_whisper_feature_extractor(snapshot_dir: Path, option: str):
    if option not in WINDOW_SECONDS:
        raise ValueError(f"unknown window option: {option}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import WhisperFeatureExtractor

    return WhisperFeatureExtractor.from_pretrained(
        str(snapshot_dir), local_files_only=True, chunk_length=WINDOW_SECONDS[option], dither=0.0
    )


def extract_window_feature(extractor: Any, window: Window, option: str) -> np.ndarray:
    features = extractor(
        window.waveform,
        sampling_rate=SAMPLE_RATE_16K,
        padding="max_length",
        max_length=WINDOW_SAMPLES[option],
        truncation=True,
        return_tensors="np",
    )["input_features"]
    result = np.asarray(features[0], dtype=np.float32)
    expected_frames = WINDOW_SAMPLES[option] // 160
    if result.shape != (80, expected_frames) or not np.isfinite(result).all():
        raise PreconditionError(
            f"Whisper frontend shape/non-finite mismatch for {option}: {result.shape}"
        )
    return result


def extract_crop_features(
    crop_windows: Sequence[Window], extractor: Any, option: str
) -> tuple[np.ndarray, list[int]]:
    if not crop_windows:
        raise PreconditionError("crop produced no windows")
    features = [extract_window_feature(extractor, window, option) for window in crop_windows]
    return np.stack(features, axis=0), [window.valid_frames for window in crop_windows]


class AudioFeatureDataset:
    """Lazy dataset; only call ID and the segment's own timing reach audio I/O."""

    def __init__(
        self, rows: Sequence[Row], audio_dir: Path, extractor: Any, option: str, *, include_targets: bool = True
    ):
        self.rows = list(rows)
        self.audio_dir = audio_dir
        self.extractor = extractor
        self.option = option
        self.include_targets = include_targets

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]
        windows = crop_resample_and_window(
            self.audio_dir / f"{row.call_id}.wav", row.start_ms, row.end_ms, WINDOW_SAMPLES[self.option]
        )
        features, valid_frames = extract_crop_features(windows, self.extractor, self.option)
        return (
            torch.from_numpy(features),
            torch.tensor(valid_frames, dtype=torch.int64),
            int(row.speaker) if self.include_targets else None,
            row,
        )


def collate_feature_rows(items: Sequence[tuple[Any, Any, int, Row]]):
    import torch

    targets = None if all(item[2] is None for item in items) else torch.tensor(
        [item[2] for item in items], dtype=torch.float32
    )
    return {
        "features": [item[0] for item in items],
        "valid_frames": [item[1] for item in items],
        "targets": targets,
        "rows": [item[3] for item in items],
    }


def _last_hidden_state(value: Any):
    if hasattr(value, "last_hidden_state"):
        return value.last_hidden_state
    if isinstance(value, (tuple, list)):
        return value[0]
    return value


def encode_whisper_windows(encoder: Any, features: Any, option: str):
    """Run the standard 30-s encoder path or the sealed local 8-s wrapper."""
    import torch
    import torch.nn.functional as F

    if option == "A":
        return _last_hidden_state(encoder(input_features=features))
    if option != "B":
        raise ValueError(f"unknown window option: {option}")
    if features.shape[-1] != 800:
        raise ValueError(f"option B expects 800 mel frames, got {features.shape[-1]}")
    hidden = F.gelu(encoder.conv1(features))
    hidden = F.gelu(encoder.conv2(hidden))
    hidden = hidden.permute(0, 2, 1)
    positions = encoder.embed_positions.weight[: hidden.shape[1]].to(
        device=hidden.device, dtype=hidden.dtype
    )
    if positions.shape[0] != 400:
        raise ValueError("option B positional embedding slice must be 400 frames")
    hidden = hidden + positions.unsqueeze(0)
    hidden = F.dropout(hidden, p=float(encoder.dropout), training=encoder.training)
    for layer in encoder.layers:
        if encoder.training and float(encoder.layerdrop) > 0.0:
            if float(torch.rand((), device=hidden.device)) < float(encoder.layerdrop):
                continue
        layer_value = layer(hidden, attention_mask=None)
        hidden = _last_hidden_state(layer_value)
    return encoder.layer_norm(hidden)


def pool_window_frames(
    encoded_windows: Any, owners: Sequence[int], valid_frames: Sequence[int], row_count: int
):
    """Concatenate valid frames per utterance, then take one utterance mean."""
    import torch

    if len(owners) != encoded_windows.shape[0] or len(valid_frames) != encoded_windows.shape[0]:
        raise ValueError("window ownership metadata length mismatch")
    per_row: list[list[Any]] = [[] for _ in range(row_count)]
    for window_index, (owner, valid) in enumerate(zip(owners, valid_frames, strict=True)):
        if not 0 <= owner < row_count:
            raise ValueError("invalid window owner")
        count = min(encoded_windows.shape[1], max(1, int(valid)))
        per_row[owner].append(encoded_windows[window_index, :count])
    pooled = []
    for frames in per_row:
        if not frames:
            raise ValueError("utterance has no encoded windows")
        pooled.append(torch.cat(frames, dim=0).mean(dim=0))
    return torch.stack(pooled, dim=0)


def forward_feature_rows(classifier: Any, batch: dict[str, Any], option: str):
    if getattr(classifier, "_m2_whisper_identity", "small") == "medium":
        from .m2_whisper_medium import forward_medium_feature_rows

        return forward_medium_feature_rows(classifier, batch, option)
    import torch

    flat = []
    valid: list[int] = []
    owners: list[int] = []
    for owner, (row_features, row_valid) in enumerate(
        zip(batch["features"], batch["valid_frames"], strict=True)
    ):
        for window_index in range(row_features.shape[0]):
            flat.append(row_features[window_index])
            valid.append(int(row_valid[window_index]))
            owners.append(owner)
    input_features = torch.stack(flat, dim=0)
    encoded = encode_whisper_windows(classifier.encoder, input_features, option)
    pooled = pool_window_frames(encoded, owners, valid, len(batch["features"]))
    return classifier.head(pooled).reshape(-1)


def build_tiny_whisper_encoder(*, d_model: int = 64, layers: int = 2, max_source_positions: int = 1500):
    """CPU test fixture only; not used by production benchmark loading."""
    from transformers.models.whisper.configuration_whisper import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    config = WhisperConfig(
        vocab_size=128,
        num_mel_bins=80,
        d_model=d_model,
        encoder_layers=layers,
        encoder_attention_heads=4,
        encoder_ffn_dim=d_model * 4,
        decoder_layers=1,
        decoder_attention_heads=4,
        decoder_ffn_dim=d_model * 4,
        max_source_positions=max_source_positions,
        dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
        encoder_layerdrop=0.0,
        decoder_layerdrop=0.0,
    )
    return WhisperEncoder(config)


class WhisperBinaryHead:
    """Small holder avoids importing torch.nn at module import time."""

    def __new__(cls, hidden_size: int):
        import torch.nn as nn

        return nn.Linear(hidden_size, 1)


def load_encoder_classifier(snapshot_dir: Path, device: Any, seed: int):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import gc
    import torch
    from transformers import WhisperModel

    torch.manual_seed(seed)
    loaded = WhisperModel.from_pretrained(str(snapshot_dir), local_files_only=True)
    _disable_gradient_checkpointing(loaded)
    encoder = loaded.encoder
    hidden_size = int(loaded.config.d_model)
    full_parameter_count = sum(parameter.numel() for parameter in loaded.parameters())
    decoder_parameter_count = sum(parameter.numel() for parameter in loaded.decoder.parameters())
    encoder_parameter_count = sum(parameter.numel() for parameter in encoder.parameters())
    del loaded.decoder
    del loaded
    gc.collect()
    head = WhisperBinaryHead(hidden_size)
    model = _classifier_holder(encoder, head)
    model.to(device)
    parameter_counts = {
        "full_model_parameters_at_load": int(full_parameter_count),
        "decoder_parameters_discarded": int(decoder_parameter_count),
        "encoder_parameters_retained": int(encoder_parameter_count),
        "head_parameters": int(sum(parameter.numel() for parameter in head.parameters())),
        "gradient_checkpointing_enabled": False,
    }
    return model, parameter_counts


def _disable_gradient_checkpointing(model: Any) -> None:
    disable = getattr(model, "gradient_checkpointing_disable", None)
    if callable(disable):
        disable()
    if bool(getattr(model, "is_gradient_checkpointing", False)):
        raise PreconditionError("Whisper gradient checkpointing must remain disabled")
    modules = model.modules() if callable(getattr(model, "modules", None)) else ()
    if any(bool(getattr(module, "gradient_checkpointing", False)) for module in modules):
        raise PreconditionError("a Whisper submodule still has gradient checkpointing enabled")


def _classifier_holder(
    encoder: Any, head: Any, *, identity: str = "small",
    gradient_checkpointing: bool = False, layer_recorder: Any = None,
):
    import torch.nn as nn

    if identity not in {"small", "medium"}:
        raise ValueError("Whisper identity must be 'small' or 'medium'")
    if identity == "small" and gradient_checkpointing:
        raise ValueError("small Whisper paths do not enable gradient checkpointing")

    class _Model(nn.Module):
        def __init__(self, encoder_module, head_module):
            super().__init__()
            self.encoder = encoder_module
            self.head = head_module
            self._m2_whisper_identity = identity
            self._m2_gradient_checkpointing = gradient_checkpointing
            self._m2_layer_recorder = layer_recorder

    return _Model(encoder, head)


def resource_snapshot(device: Any | None = None) -> dict[str, Any]:
    snapshot: dict[str, Any] = {"pid": os.getpid()}
    try:
        import psutil

        snapshot.update(
            {
                "host_available_bytes": int(psutil.virtual_memory().available),
                "process_rss_bytes": int(psutil.Process().memory_info().rss),
                "cpu_percent": float(psutil.cpu_percent(interval=None)),
                "load_average": [float(value) for value in os.getloadavg()],
            }
        )
    except Exception:
        snapshot["host_resource_snapshot_available"] = False
    try:
        import torch

        if torch.cuda.is_available():
            if device is None:
                selected = torch.cuda.current_device()
            else:
                selected = torch.device(device) if isinstance(device, str) else device
                if hasattr(selected, "index") and selected.index is None:
                    selected = torch.cuda.current_device()
            snapshot.update(
                {
                    "cuda_device_index": int(selected.index if hasattr(selected, "index") else selected),
                    "cuda_allocated_bytes": int(torch.cuda.memory_allocated(selected)),
                    "cuda_reserved_bytes": int(torch.cuda.memory_reserved(selected)),
                }
            )
    except Exception:
        snapshot["cuda_resource_snapshot_available"] = False
    return snapshot


class LiveObserver:
    """Atomic heartbeat/status plus append-only human-readable run log."""

    def __init__(self, status_path: Path, terminal_path: Path, log_path: Path, device: Any):
        self.status_path = status_path
        self.terminal_path = terminal_path
        self.log_path = log_path
        self.device = str(device)
        self.started = time.monotonic()
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.phase = "verify"
        self.completed = 0
        self.total = 1
        self.phase_started = time.monotonic()
        self.last_written = 0.0
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(self, message: str) -> None:
        # The task redirects this process's stdout/stderr to run.log. Writing
        # through one descriptor avoids offset races with shell redirection.
        print(message.rstrip(), flush=True)

    def _payload(self, status: str, detail: str | None = None) -> dict[str, Any]:
        now = time.monotonic()
        phase_elapsed = max(now - self.phase_started, 0.0)
        throughput = self.completed / phase_elapsed if self.completed > 0 and phase_elapsed > 0 else None
        payload: dict[str, Any] = {
            "schema_version": 1,
            "status": status,
            "phase": self.phase,
            "completed": self.completed,
            "total": self.total,
            "elapsed_seconds": now - self.started,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            "resource": resource_snapshot(self.device),
            "throughput_per_second": throughput,
            "estimated_remaining_seconds": (
                max(self.total - self.completed, 0) / throughput if throughput and self.completed < self.total else None
            ),
        }
        if detail is not None:
            payload["detail"] = detail
        return payload

    def update(self, *, status: str = "running", detail: str | None = None, force: bool = False) -> None:
        with self.lock:
            now = time.monotonic()
            if not force and now - self.last_written < 30.0 and self.completed < self.total:
                return
            atomic_json(self.status_path, self._payload(status, detail))
            self.last_written = now
            self._log(
                f"status={status} phase={self.phase} completed={self.completed}/{self.total} detail={detail or ''}"
            )

    def _heartbeat(self) -> None:
        while not self.stop_event.wait(30.0):
            try:
                self.update(detail="heartbeat", force=True)
            except Exception:
                self._log("heartbeat status update failed\n" + traceback.format_exc())

    def start(self) -> None:
        self._log(f"run start pid={os.getpid()} device={self.device}")
        self.update(force=True, detail="run_start")
        self.thread = threading.Thread(target=self._heartbeat, name="m2-whisper-heartbeat", daemon=True)
        self.thread.start()

    def phase_start(self, phase: str, total: int) -> None:
        self.phase = phase
        self.completed = 0
        self.total = int(total)
        self.phase_started = time.monotonic()
        self._log(f"phase_start phase={phase} total={total}")
        self.update(force=True, detail="phase_start")

    def progress(self, completed: int, detail: str | None = None) -> None:
        self.completed = int(completed)
        self.update(detail=detail)

    def phase_end(self, detail: str | None = None) -> None:
        self.completed = self.total
        self.update(force=True, detail=detail or "phase_end")
        self._log(f"phase_end phase={self.phase} completed={self.completed}/{self.total}")

    def terminal(self, status: str, *, detail: str | None = None) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        payload = self._payload(status, detail)
        atomic_json(self.terminal_path, payload, write_once=True)
        self._log(f"terminal status={status} phase={self.phase} detail={detail or ''}")


def _load_rows_jsonl(path: Path) -> list[Row]:
    rows: list[Row] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line:
            raise ArtifactError(f"empty row line at {line_number}")
        try:
            item = json.loads(line)
            if set(item) != {"call_id", "startAt", "endAt", "duration_ms", "bin", "speaker"}:
                raise ArtifactError(f"unexpected row fields at line {line_number}")
            row = Row(
                call_id=item["call_id"],
                start_ms=_strict_integer(item["startAt"], "startAt"),
                end_ms=_strict_integer(item["endAt"], "endAt"),
                speaker=_strict_integer(item["speaker"], "speaker"),
                bin_id=_strict_integer(item["bin"], "bin"),
            )
        except Exception as exc:
            raise ArtifactError(f"invalid rows.jsonl line {line_number}") from exc
        if row.speaker not in (0, 1) or row.duration_ms <= 0 or not 0 <= row.bin_id < N_BINS:
            raise ArtifactError(f"invalid row contract at line {line_number}")
        if item.get("duration_ms") != row.duration_ms:
            raise ArtifactError(f"row duration mismatch at line {line_number}")
        rows.append(row)
    return rows


def verify_sealed_artifacts(
    protocol_path: Path, expected_code_sha256: Sequence[str]
) -> tuple[dict[str, Any], list[Row], dict[str, str]]:
    actual_code = verify_expected_code_hashes(expected_code_sha256)
    expected_protocol_path = ROOT / "outputs/m2_whisper_feasibility_20260923_v2/protocol.json"
    if protocol_path.resolve() != expected_protocol_path.resolve():
        raise ArtifactError("protocol path differs from versioned task output")
    protocol_sha = verify_sidecar(protocol_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("schema_version") != 2 or protocol.get("mission") != 2:
        raise ArtifactError("protocol schema/mission mismatch")
    if protocol.get("metric_class") != "feasibility_cost_only" or protocol.get("official_score") is not False:
        raise ArtifactError("protocol is not cost-only/development-only")
    if protocol.get("accuracy_measured") is not False or protocol.get("threshold_used") is not False:
        raise ArtifactError("cost benchmark protocol claims a score/threshold use")
    if (
        protocol.get("model_source") != MODEL_SOURCE
        or protocol.get("model_revision") != MODEL_REVISION
        or protocol.get("deployment_batch_size") != M2_WHISPER_DEPLOYMENT_BATCH_SIZE
        or protocol.get("training_effective_batch_size") != TRAIN_EFFECTIVE_BATCH_SIZE
        or protocol.get("decision_threshold") != FIXED_DECISION_THRESHOLD
        or protocol.get("selection_seed") != SELECTION_SEED
        or protocol.get("selection_rows_per_bin") != SAMPLE_PER_BIN
    ):
        raise ArtifactError("sealed model/batch/threshold/sample contract mismatch")
    if protocol.get("split_manifest_sha256") != SPLIT_SHA256:
        raise ArtifactError("sealed split SHA mismatch")
    if protocol.get("code_sha256") != actual_code:
        raise ArtifactError("sealed source/test SHA differs from current code")
    review_attestation = verify_review_attestation(actual_code)
    if protocol.get("review_attestation") != review_attestation:
        raise ArtifactError("sealed protocol is not bound to the current passing review attestation")
    if protocol.get("task_sha256") != TASK_SHA256 or protocol.get("proposal_sha256") != PROPOSAL_SHA256:
        raise ArtifactError("sealed design document SHA mismatch")
    if protocol.get("training_preconditions_expected") != expected_training_preconditions(SealExpectations()):
        raise ArtifactError("sealed expected Training-train preconditions differ from task")
    if protocol.get("training_preconditions") != expected_training_preconditions(SealExpectations()):
        raise ArtifactError("observed Training-train preconditions do not match sealed expectations")
    if protocol.get("benchmark_contract") != benchmark_contract_manifest():
        raise ArtifactError("sealed benchmark constants differ from the reviewed fixed contract")
    snapshot_source_path = ROOT / "outputs/m1_whisper_frozen_probe_protocol_20260921.json"
    snapshot_files, snapshot_source_sha = load_snapshot_hash_manifest(snapshot_source_path)
    if (
        protocol.get("snapshot_source_sha256") != snapshot_source_sha
        or protocol.get("snapshot_files_sha256") != snapshot_files
    ):
        raise ArtifactError("sealed snapshot manifest differs from pinned M1 protocol")
    bundle = protocol_path.parent
    rows_path = bundle / "rows.jsonl"
    excluded_path = bundle / "excluded_duplicate_keys.json"
    rows_sha = verify_sidecar(rows_path)
    excluded_sha = verify_sidecar(excluded_path)
    if rows_sha != protocol.get("rows_sha256") or excluded_sha != protocol.get("excluded_duplicate_keys_sha256"):
        raise ArtifactError("sealed row/duplicate-key SHA differs from protocol")
    rows = _load_rows_jsonl(rows_path)
    if len(rows) != N_BINS * SAMPLE_PER_BIN:
        raise ArtifactError("sealed row count mismatch")
    if len({row.key for row in rows}) != len(rows):
        raise ArtifactError("sealed row keys are not unique")
    bin_counts = collections.Counter(row.bin_id for row in rows)
    if bin_counts != collections.Counter({index: SAMPLE_PER_BIN for index in range(N_BINS)}):
        raise ArtifactError("sealed sample does not contain exactly 200 rows per bin")
    if sha256_bytes(canonical_selection_bytes(rows)) != protocol.get("selection_keys_sha256"):
        raise ArtifactError("selection key SHA mismatch")
    bin_stats = protocol.get("duration_bin_stats")
    if not isinstance(bin_stats, dict) or sum(bin_stats.get("N_d", [])) != EXPECTED_TRAIN_ROWS:
        raise ArtifactError("sealed N_d does not cover all Training-train rows")
    if any(
        bin_stats.get(key) is None or len(bin_stats[key]) != N_BINS
        for key in ("N_d", "E_d", "N_d_duplicate_rows", "lo_d", "hi_d", "median_d")
    ):
        raise ArtifactError("sealed duration-bin statistics are incomplete")
    if (
        sum(bin_stats["E_d"]) + sum(bin_stats["N_d_duplicate_rows"]) != EXPECTED_TRAIN_ROWS
        or sum(bin_stats["N_d_duplicate_rows"]) != EXPECTED_DUPLICATE_ROWS
        or sum(protocol.get("internal_valid_cost_bin_counts_M_d", [])) != EXPECTED_VALID_ROWS
    ):
        raise ArtifactError("sealed bin population/imputation counts mismatch")
    if any(assign_duration_bin(row.duration_ms, bin_stats) != row.bin_id for row in rows):
        raise ArtifactError("selected row bin does not match its duration")
    if rows != sorted(rows, key=lambda row: (row.bin_id, sort_key(row))):
        raise ArtifactError("sealed rows are not in canonical bin/key order")
    excluded_payload = json.loads(excluded_path.read_text(encoding="utf-8"))
    if not isinstance(excluded_payload, list):
        raise ArtifactError("excluded duplicate key file must be a JSON array")
    excluded_keys: set[tuple[str, int, int]] = set()
    excluded_rows = 0
    for item in excluded_payload:
        if not isinstance(item, list) or len(item) != 4:
            raise ArtifactError("invalid excluded interval record")
        call_id, start_ms, end_ms, count = item
        key = (str(call_id), _strict_integer(start_ms, "excluded.startAt"), _strict_integer(end_ms, "excluded.endAt"))
        multiplicity = _strict_integer(count, "excluded.count")
        if multiplicity < 2 or key in excluded_keys:
            raise ArtifactError("excluded interval keys are duplicated or have invalid multiplicity")
        excluded_keys.add(key)
        excluded_rows += multiplicity
    if excluded_rows != protocol.get("excluded_duplicate_rows") or len(excluded_keys) != protocol.get("excluded_duplicate_groups"):
        raise ArtifactError("excluded duplicate population count differs from protocol")
    if excluded_keys & {row.key for row in rows}:
        raise ArtifactError("selected rows include an excluded duplicate interval")
    if sha256_file(TASK_PATH) != TASK_SHA256 or sha256_file(PROPOSAL_PATH) != PROPOSAL_SHA256:
        raise ArtifactError("design document changed after seal")
    return {**protocol, "protocol_sha256": protocol_sha}, rows, actual_code


class BinBoundaryBatchSampler:
    """Sequential batches which never combine two duration bins."""

    def __init__(self, rows: Sequence[Row], batch_size: int):
        self.rows = rows
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

    def __iter__(self):
        for bin_id in range(N_BINS):
            indices = [index for index, row in enumerate(self.rows) if row.bin_id == bin_id]
            for offset in range(0, len(indices), self.batch_size):
                yield indices[offset : offset + self.batch_size]

    def __len__(self) -> int:
        return sum(
            math.ceil(sum(row.bin_id == bin_id for row in self.rows) / self.batch_size)
            for bin_id in range(N_BINS)
        )


def _make_bin_loader(
    rows: Sequence[Row], audio_dir: Path, extractor: Any, option: str, *, batch_size: int, include_targets: bool
):
    from torch.utils.data import DataLoader

    dataset = AudioFeatureDataset(rows, audio_dir, extractor, option, include_targets=include_targets)
    sampler = BinBoundaryBatchSampler(rows, batch_size)
    return dataset, DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=8,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=2,
        collate_fn=collate_feature_rows,
    )


def _move_batch(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    targets = batch["targets"]
    return {
        "features": [value.to(device, non_blocking=True) for value in batch["features"]],
        "valid_frames": batch["valid_frames"],
        "targets": targets.to(device, non_blocking=True) if targets is not None else None,
        "rows": batch["rows"],
    }


def _train_optimizer_group(
    model: Any,
    micro_batches: Sequence[dict[str, Any]],
    optimizer: Any,
    option: str,
    device: Any,
) -> int:
    import torch
    import torch.nn.functional as F

    effective_rows = sum(len(batch["rows"]) for batch in micro_batches)
    if effective_rows <= 0 or effective_rows > TRAIN_EFFECTIVE_BATCH_SIZE:
        raise ValueError("invalid effective training row count")
    optimizer.zero_grad(set_to_none=True)
    for cpu_batch in micro_batches:
        batch = _move_batch(cpu_batch, device)
        if batch["targets"] is None:
            raise ValueError("training batch has no speaker targets")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = forward_feature_rows(model, batch, option)
            loss = F.binary_cross_entropy_with_logits(
                logits.float(), batch["targets"].float(), reduction="sum"
            ) / effective_rows
        loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return effective_rows


def _optimizer_from_task(model: Any):
    import torch

    return torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)


def _step_time_stats(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.quantile(arr, 0.50)),
        "p95": float(np.quantile(arr, 0.95)),
    }


def _safe_write_partial(path: Path, value: dict[str, Any]) -> None:
    atomic_json(path, value)


def _logit_for_feature_rows(model: Any, feature_rows: Sequence[tuple[np.ndarray, Sequence[int]]], option: str, device: Any):
    import torch

    batch = {
        "features": [torch.from_numpy(features).to(device) for features, _ in feature_rows],
        "valid_frames": [torch.tensor(valid, dtype=torch.int64) for _, valid in feature_rows],
        "targets": None,
        "rows": [None] * len(feature_rows),
    }
    return forward_feature_rows(model, batch, option)


def _gradient_canary(model: Any, feature_pair: tuple[np.ndarray, Sequence[int]], device: Any) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    features, valid = feature_pair
    feature_rows = [(features, valid) for _ in range(TRAIN_EFFECTIVE_BATCH_SIZE)]
    targets = torch.tensor(
        [float(index % 2) for index in range(TRAIN_EFFECTIVE_BATCH_SIZE)], device=device, dtype=torch.float32
    )

    def gradient_for(micro_size: int) -> list[Any]:
        model.zero_grad(set_to_none=True)
        torch.manual_seed(SELECTION_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SELECTION_SEED)
        for begin in range(0, TRAIN_EFFECTIVE_BATCH_SIZE, micro_size):
            end = min(TRAIN_EFFECTIVE_BATCH_SIZE, begin + micro_size)
            batch = {
                "features": [torch.from_numpy(value).to(device) for value, _ in feature_rows[begin:end]],
                "valid_frames": [torch.tensor(counts, dtype=torch.int64) for _, counts in feature_rows[begin:end]],
                "targets": targets[begin:end],
                "rows": [None] * (end - begin),
            }
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = forward_feature_rows(model, batch, "A")
                loss = F.binary_cross_entropy_with_logits(
                    logits.float(), batch["targets"], reduction="sum"
                ) / TRAIN_EFFECTIVE_BATCH_SIZE
            loss.backward()
        return [
            parameter.grad.detach().float().cpu().clone()
            for parameter in model.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]

    model.train()
    p16 = gradient_for(16)
    model.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    p8 = gradient_for(8)
    if len(p16) != len(p8):
        raise RuntimeError("P16/P8 gradient parameter count differs")
    max_abs = 0.0
    max_rel = 0.0
    allclose = True
    for grad16, grad8 in zip(p16, p8, strict=True):
        difference = (grad16 - grad8).abs()
        max_abs = max(max_abs, float(difference.max().item()))
        denominator = torch.maximum(grad16.abs(), grad8.abs()).clamp_min(1e-6)
        max_rel = max(max_rel, float((difference / denominator).max().item()))
        allowed = 1e-2 + 1e-2 * torch.maximum(grad16.abs(), grad8.abs())
        allclose = allclose and bool(torch.all(difference <= allowed).item())
    model.zero_grad(set_to_none=True)
    return {
        "max_absolute_gradient_difference": max_abs,
        "max_relative_gradient_difference": max_rel,
        "absolute_tolerance": 1e-2,
        "relative_tolerance": 1e-2,
        "passed": allclose,
        "effective_rows": TRAIN_EFFECTIVE_BATCH_SIZE,
        "policies": ["P16", "P8"],
    }


class CanaryFailure(RuntimeError):
    pass


def run_gpu_canaries(snapshot_dir: Path, expected_snapshot: dict[str, str], device: Any) -> dict[str, Any]:
    """Run synthetic shape, batch-invariance, finite-logit and grad canaries."""
    import torch

    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise PreconditionError("GPU canaries require TF32 disabled for stable batch-composition checks")
    verify_snapshot_directory(snapshot_dir, expected_snapshot)
    torch.manual_seed(SELECTION_SEED)
    model, parameter_counts = load_encoder_classifier(snapshot_dir, device, SELECTION_SEED)
    details: dict[str, Any] = {
        "parameter_counts": parameter_counts,
        "options": {},
        "passed": True,
        "cuda_matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
    }
    config = model.encoder.config
    dropout_values = {
        "dropout": float(config.dropout),
        "attention_dropout": float(config.attention_dropout),
        "activation_dropout": float(config.activation_dropout),
        "encoder_layerdrop": float(config.encoder_layerdrop),
    }
    details["dropout_values"] = dropout_values

    try:
        for option in ("A", "B"):
            extractor = make_whisper_feature_extractor(snapshot_dir, option)
            window_samples = WINDOW_SAMPLES[option]
            lengths = [320, window_samples, window_samples + 1, 95 * SAMPLE_RATE_16K]
            expected_valid = (
                [[1], [1500], [1500, 1], [1500, 1500, 1500, 250]]
                if option == "A"
                else [[1], [400], [400, 1], [400] * 11 + [350]]
            )
            expected_window_count = [1, 1, 2, math.ceil((95 * SAMPLE_RATE_16K) / window_samples)]
            canary_rows: list[tuple[np.ndarray, list[int]]] = []
            shapes = []
            for length, valid_expected, windows_expected in zip(
                lengths, expected_valid, expected_window_count, strict=True
            ):
                time_axis = np.arange(length, dtype=np.float32) / SAMPLE_RATE_16K
                synthetic = (0.05 * np.sin(2.0 * np.pi * 440.0 * time_axis)).astype(np.float32)
                windows = split_into_windows(synthetic, window_samples)
                valid = [item.valid_frames for item in windows]
                if len(windows) != windows_expected or valid != valid_expected:
                    raise CanaryFailure(f"{option} window/n_valid canary mismatch at length={length}")
                features, feature_valid = extract_crop_features(windows, extractor, option)
                if feature_valid != valid_expected:
                    raise CanaryFailure(f"{option} frontend valid-frame mismatch at length={length}")
                if not np.isfinite(features).all():
                    raise CanaryFailure(f"{option} frontend produced non-finite values")
                canary_rows.append((features, valid))
                shapes.append({"samples": length, "windows": len(windows), "valid_frames": valid, "feature_shape": list(features.shape)})

            model.eval()
            with torch.no_grad():
                eval_logits = []
                for row in canary_rows:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        logit = _logit_for_feature_rows(model, [row], option, device)
                    if not torch.isfinite(logit).all():
                        raise CanaryFailure(f"{option} eval produced non-finite logits")
                    eval_logits.append(float(logit.float().item()))

                target = canary_rows[0]
                companion = canary_rows[1]
                target_alone = _logit_for_feature_rows(model, [target], option, device).float()[0]
                with_companion = _logit_for_feature_rows(model, [target, companion], option, device).float()[0]
                eval_fp32_delta = float((target_alone - with_companion).abs().item())
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    target_alone_fp16 = _logit_for_feature_rows(model, [target], option, device).float()[0]
                    with_companion_fp16 = _logit_for_feature_rows(
                        model, [target, companion], option, device
                    ).float()[0]
                eval_fp16_delta = float((target_alone_fp16 - with_companion_fp16).abs().item())
                if eval_fp32_delta > 1e-4 or eval_fp16_delta > 1e-2:
                    raise CanaryFailure(f"{option} eval batch-composition invariance failed")

            train_invariance: dict[str, Any]
            model.train()
            torch.manual_seed(SELECTION_SEED)
            torch.cuda.manual_seed_all(SELECTION_SEED)
            train_alone = _logit_for_feature_rows(model, [target], option, device).float()[0]
            torch.manual_seed(SELECTION_SEED)
            torch.cuda.manual_seed_all(SELECTION_SEED)
            train_with = _logit_for_feature_rows(model, [target, companion], option, device).float()[0]
            train_delta = float((train_alone - train_with).abs().item())
            if train_delta > 1e-4:
                raise CanaryFailure(f"{option} train-mode batch-composition invariance failed")
            train_invariance = {"fp32_abs_delta": train_delta, "passed": True}

            details["options"][option] = {
                "canary_shapes": shapes,
                "finite_logits_fp16": eval_logits,
                "eval_fp32_batch_delta": eval_fp32_delta,
                "eval_fp16_batch_delta": eval_fp16_delta,
                "train_batch_delta": train_invariance,
                "positional_embedding_shape": list(model.encoder.embed_positions.weight.shape),
            }

        # The P16/P8 gradient canary uses one short synthetic row repeated 16 times.
        # Option A is the registered effective-batch contract.
        model.train()
        extractor_a = make_whisper_feature_extractor(snapshot_dir, "A")
        short = np.zeros(320, dtype=np.float32)
        short_windows = split_into_windows(short, WINDOW_SAMPLES["A"])
        feature_a, valid_a = extract_crop_features(short_windows, extractor_a, "A")
        details["p16_p8_gradient"] = _gradient_canary(model, (feature_a, valid_a), device)
        if not details["p16_p8_gradient"]["passed"]:
            raise CanaryFailure("P16/P8 BF16 gradient equivalence failed")
        details["passed"] = True
        details["resource_after_canary"] = resource_snapshot(device)
        return details
    except Exception as exc:
        details["passed"] = False
        details["failure"] = f"{type(exc).__name__}: {exc}"
        details["traceback"] = traceback.format_exc()
        details["resource_at_failure"] = resource_snapshot(device)
        return details
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _window_count_in_batch(batch: dict[str, Any]) -> int:
    return sum(int(value.shape[0]) for value in batch["features"])


def _window_count_distribution(rows: Sequence[Row], option: str) -> dict[str, int]:
    counts: collections.Counter[int] = collections.Counter()
    for row in rows:
        duration_samples_16k = math.ceil(row.duration_ms * SAMPLE_RATE_16K / 1000)
        number = math.ceil(duration_samples_16k / WINDOW_SAMPLES[option])
        counts[number] += 1
    return {str(key): counts[key] for key in sorted(counts)}


def _autocast_inference(model: Any, batch: dict[str, Any], option: str, device: Any):
    import torch

    batch = _move_batch(batch, device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = forward_feature_rows(model, batch, option)
    if not torch.isfinite(logits).all():
        raise PreconditionError("inference cost pass produced non-finite logits")
    return logits


def _train_combo(
    *,
    option: str,
    policy: str,
    rows: Sequence[Row],
    audio_dir: Path,
    snapshot_dir: Path,
    extractor: Any,
    device: Any,
    reporter: LiveObserver,
    partial_path: Path,
) -> dict[str, Any]:
    import gc
    import torch
    from torch.utils.data import Subset

    micro_size = 16 if policy == "P16" else 8
    accumulation = 1 if policy == "P16" else 2
    result: dict[str, Any] = {
        "option": option,
        "mode": f"train_{policy}",
        "status": "running",
        "microbatch_rows": micro_size,
        "grad_accumulation_steps": accumulation,
        "effective_batch_rows": TRAIN_EFFECTIVE_BATCH_SIZE,
        "per_bin": {},
    }
    model = optimizer = None
    loader = None
    start_all = time.perf_counter()
    try:
        torch.cuda.reset_peak_memory_stats(device)
        model, parameters = load_encoder_classifier(snapshot_dir, device, SELECTION_SEED)
        model.train()
        optimizer = _optimizer_from_task(model)
        result["parameter_counts"] = parameters

        dataset = AudioFeatureDataset(rows, audio_dir, extractor, option, include_targets=True)
        warmup_indices = [index % len(dataset) for index in range(50 * TRAIN_EFFECTIVE_BATCH_SIZE)]
        warmup_dataset = Subset(dataset, warmup_indices)
        loader = torch.utils.data.DataLoader(
            warmup_dataset,
            batch_size=micro_size,
            shuffle=False,
            drop_last=False,
            num_workers=8,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=2,
            collate_fn=collate_feature_rows,
        )
        reporter.phase_start(f"{option}_train_{policy}_warmup", 50)
        warm_iterator = iter(loader)
        warm_step_times = []
        for step in range(50):
            begin = time.perf_counter()
            micros = [next(warm_iterator) for _ in range(accumulation)]
            _train_optimizer_group(model, micros, optimizer, option, device)
            torch.cuda.synchronize(device)
            warm_step_times.append(time.perf_counter() - begin)
            reporter.progress(step + 1, detail="warmup_optimizer_step")
        reporter.phase_end("warmup_complete")
        del warm_iterator, loader, warmup_dataset
        loader = None
        del dataset
        gc.collect()

        all_completed = 0
        all_rows_seconds = 0.0
        all_windows = 0
        all_step_times: list[float] = []
        dataset, loader = _make_bin_loader(
            rows, audio_dir, extractor, option, batch_size=micro_size, include_targets=True
        )
        iterator = iter(loader)
        reporter.phase_start(f"{option}_train_{policy}_measure", N_BINS * SAMPLE_PER_BIN)
        for bin_id in range(N_BINS):
            bin_rows = [row for row in rows if row.bin_id == bin_id]
            bin_completed = 0
            bin_elapsed = 0.0
            bin_step_times: list[float] = []
            bin_windows = 0
            while bin_completed < len(bin_rows):
                effective = min(TRAIN_EFFECTIVE_BATCH_SIZE, len(bin_rows) - bin_completed)
                micros_needed = math.ceil(effective / micro_size)
                start = time.perf_counter()
                micros = [next(iterator) for _ in range(micros_needed)]
                batch_rows = sum(len(item["rows"]) for item in micros)
                batch_windows = sum(_window_count_in_batch(item) for item in micros)
                if batch_rows != effective:
                    raise AssertionError(f"effective batch mismatch: {batch_rows} != {effective}")
                _train_optimizer_group(model, micros, optimizer, option, device)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start
                bin_elapsed += elapsed
                bin_step_times.append(elapsed)
                all_step_times.append(elapsed)
                bin_completed += batch_rows
                all_completed += batch_rows
                bin_windows += batch_windows
                all_windows += batch_windows
                reporter.progress(all_completed, detail=f"bin={bin_id};optimizer_step")
            rate = bin_elapsed / len(bin_rows)
            all_rows_seconds += bin_elapsed
            result["per_bin"][str(bin_id)] = {
                "rows": len(bin_rows),
                "elapsed_seconds": bin_elapsed,
                "seconds_per_row": rate,
                "rows_per_second": len(bin_rows) / bin_elapsed if bin_elapsed > 0 else None,
                "window_count": bin_windows,
                "window_seconds": bin_windows * WINDOW_SECONDS[option],
                "window_seconds_per_second": (
                    bin_windows * WINDOW_SECONDS[option] / bin_elapsed if bin_elapsed > 0 else None
                ),
                "optimizer_step_seconds": _step_time_stats(bin_step_times),
            }
        reporter.phase_end("measurement_complete")
        del iterator, loader, dataset
        loader = None
        gc.collect()
        allocated = int(torch.cuda.max_memory_allocated(device))
        reserved = int(torch.cuda.max_memory_reserved(device))
        result.update(
            {
                "status": "complete",
                "elapsed_seconds": time.perf_counter() - start_all,
                "measured_rows": all_completed,
                "rows_per_second": all_completed / all_rows_seconds,
                "window_count": all_windows,
                "window_seconds_per_second": all_windows * WINDOW_SECONDS[option] / all_rows_seconds,
                "warmup_optimizer_step_seconds": _step_time_stats(warm_step_times),
                "measured_optimizer_step_seconds": _step_time_stats(all_step_times),
                "max_memory_allocated_bytes": allocated,
                "max_memory_reserved_bytes": reserved,
                "window_count_distribution": _window_count_distribution(rows, option),
            }
        )
        if reserved > MAX_RESERVED_BYTES:
            result["status"] = "exceeded"
            result["exceeded_reason"] = "reserved_memory_above_32_GiB"
    except torch.cuda.OutOfMemoryError as exc:
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass
        result.update(
            {
                "status": "exceeded",
                "exceeded_reason": "cuda_oom",
                "error": str(exc),
                "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                "elapsed_seconds": time.perf_counter() - start_all,
            }
        )
        torch.cuda.empty_cache()
    except Exception as exc:
        result.update(
            {
                "status": "crashed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "elapsed_seconds": time.perf_counter() - start_all,
            }
        )
        _safe_write_partial(partial_path, result)
        raise
    finally:
        if loader is not None:
            del loader
        if optimizer is not None:
            del optimizer
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()
    _safe_write_partial(partial_path, result)
    return result


def _inference_combo(
    *,
    option: str,
    rows: Sequence[Row],
    audio_dir: Path,
    snapshot_dir: Path,
    extractor: Any,
    device: Any,
    reporter: LiveObserver,
    partial_path: Path,
) -> dict[str, Any]:
    import gc
    import torch
    from torch.utils.data import Subset

    result: dict[str, Any] = {"option": option, "mode": "infer_b16", "status": "running", "per_bin": {}}
    model = loader = None
    start_all = time.perf_counter()
    try:
        torch.cuda.reset_peak_memory_stats(device)
        model, parameters = load_encoder_classifier(snapshot_dir, device, SELECTION_SEED)
        model.eval()
        result["parameter_counts"] = parameters
        dataset = AudioFeatureDataset(rows, audio_dir, extractor, option, include_targets=False)
        warmup_indices = [index % len(dataset) for index in range(50 * M2_WHISPER_DEPLOYMENT_BATCH_SIZE)]
        warmup_dataset = Subset(dataset, warmup_indices)
        loader = torch.utils.data.DataLoader(
            warmup_dataset,
            batch_size=M2_WHISPER_DEPLOYMENT_BATCH_SIZE,
            shuffle=False,
            drop_last=False,
            num_workers=8,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=2,
            collate_fn=collate_feature_rows,
        )
        reporter.phase_start(f"{option}_infer_b16_warmup", 50)
        warm_iterator = iter(loader)
        warm_batch_times = []
        with torch.no_grad():
            for step in range(50):
                begin = time.perf_counter()
                batch = next(warm_iterator)
                _autocast_inference(model, batch, option, device)
                torch.cuda.synchronize(device)
                warm_batch_times.append(time.perf_counter() - begin)
                reporter.progress(step + 1, detail="warmup_inference_batch")
        reporter.phase_end("warmup_complete")
        del warm_iterator, loader, warmup_dataset
        loader = None
        del dataset
        gc.collect()

        all_completed = 0
        all_elapsed = 0.0
        all_windows = 0
        all_times: list[float] = []
        dataset, loader = _make_bin_loader(
            rows,
            audio_dir,
            extractor,
            option,
            batch_size=M2_WHISPER_DEPLOYMENT_BATCH_SIZE,
            include_targets=False,
        )
        iterator = iter(loader)
        reporter.phase_start(f"{option}_infer_b16_measure", N_BINS * SAMPLE_PER_BIN)
        for bin_id in range(N_BINS):
            bin_rows = [row for row in rows if row.bin_id == bin_id]
            bin_completed = 0
            bin_elapsed = 0.0
            bin_times: list[float] = []
            bin_windows = 0
            while bin_completed < len(bin_rows):
                begin = time.perf_counter()
                batch = next(iterator)
                rows_in_batch = len(batch["rows"])
                windows_in_batch = _window_count_in_batch(batch)
                _autocast_inference(model, batch, option, device)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - begin
                bin_elapsed += elapsed
                bin_times.append(elapsed)
                all_times.append(elapsed)
                bin_completed += rows_in_batch
                all_completed += rows_in_batch
                bin_windows += windows_in_batch
                all_windows += windows_in_batch
                reporter.progress(all_completed, detail=f"bin={bin_id};inference_batch")
            rate = bin_elapsed / len(bin_rows)
            all_elapsed += bin_elapsed
            result["per_bin"][str(bin_id)] = {
                "rows": len(bin_rows),
                "elapsed_seconds": bin_elapsed,
                "seconds_per_row": rate,
                "rows_per_second": len(bin_rows) / bin_elapsed if bin_elapsed > 0 else None,
                "window_count": bin_windows,
                "window_seconds": bin_windows * WINDOW_SECONDS[option],
                "window_seconds_per_second": (
                    bin_windows * WINDOW_SECONDS[option] / bin_elapsed if bin_elapsed > 0 else None
                ),
                "batch_seconds": _step_time_stats(bin_times),
            }
        reporter.phase_end("measurement_complete")
        del iterator, loader, dataset
        loader = None
        gc.collect()
        allocated = int(torch.cuda.max_memory_allocated(device))
        reserved = int(torch.cuda.max_memory_reserved(device))
        result.update(
            {
                "status": "complete",
                "elapsed_seconds": time.perf_counter() - start_all,
                "measured_rows": all_completed,
                "rows_per_second": all_completed / all_elapsed,
                "window_count": all_windows,
                "window_seconds_per_second": all_windows * WINDOW_SECONDS[option] / all_elapsed,
                "warmup_inference_batch_seconds": _step_time_stats(warm_batch_times),
                "measured_inference_batch_seconds": _step_time_stats(all_times),
                "max_memory_allocated_bytes": allocated,
                "max_memory_reserved_bytes": reserved,
                "window_count_distribution": _window_count_distribution(rows, option),
            }
        )
        if reserved > MAX_RESERVED_BYTES:
            result["status"] = "exceeded"
            result["exceeded_reason"] = "reserved_memory_above_32_GiB"
    except torch.cuda.OutOfMemoryError as exc:
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass
        result.update(
            {
                "status": "exceeded",
                "exceeded_reason": "cuda_oom",
                "error": str(exc),
                "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                "elapsed_seconds": time.perf_counter() - start_all,
            }
        )
        torch.cuda.empty_cache()
    except Exception as exc:
        result.update(
            {
                "status": "crashed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "elapsed_seconds": time.perf_counter() - start_all,
            }
        )
        _safe_write_partial(partial_path, result)
        raise
    finally:
        if loader is not None:
            del loader
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()
    _safe_write_partial(partial_path, result)
    return result


def _estimate_from_rates(
    combo: dict[str, Any] | None, weights: Sequence[int]
) -> tuple[float | None, dict[str, float]]:
    if not combo or combo.get("status") not in {"complete", "exceeded"}:
        return None, {}
    per_bin = combo.get("per_bin")
    if not isinstance(per_bin, dict) or set(per_bin) != {str(index) for index in range(N_BINS)}:
        return None, {}
    rates = {}
    for index in range(N_BINS):
        item = per_bin[str(index)]
        rate = item.get("seconds_per_row")
        rows = item.get("rows")
        if not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0 or rows != SAMPLE_PER_BIN:
            return None, {}
        rates[str(index)] = float(rate)
    estimate = sum(int(weights[index]) * rates[str(index)] for index in range(N_BINS))
    return estimate, rates


def evaluate_cost_gates(
    protocol: dict[str, Any],
    combos: dict[str, dict[str, Any]],
    canary: dict[str, Any],
) -> dict[str, Any]:
    stats = protocol["duration_bin_stats"]
    N_d = stats["N_d"]
    M_d = protocol["internal_valid_cost_bin_counts_M_d"]
    train_estimates: dict[str, float | None] = {}
    policy_detail: dict[str, Any] = {}
    for policy in ("P16", "P8"):
        estimate, rates = _estimate_from_rates(combos.get(f"A_train_{policy}"), N_d)
        train_estimates[policy] = estimate
        memory = combos.get(f"A_train_{policy}", {}).get("max_memory_reserved_bytes")
        policy_detail[policy] = {
            "train_epoch_seconds_estimate": estimate,
            "train_epoch_hours_estimate": estimate / 3600 if estimate is not None else None,
            "train_rates_seconds_per_row_by_bin": rates,
            "max_memory_reserved_bytes": memory,
        }
    infer_combo = combos.get("A_infer_b16")
    infer_rates_estimate, infer_rates = _estimate_from_rates(infer_combo, [0] * N_BINS)
    if infer_rates_estimate is None:
        validation_estimate = None
        worst_bin_validation_estimate = None
        internal_valid_estimate = None
    else:
        validation_estimate = 111_947 * sum(
            (int(N_d[index]) / EXPECTED_TRAIN_ROWS) * infer_rates[str(index)] for index in range(N_BINS)
        )
        worst_bin_validation_estimate = 111_947 * max(infer_rates.values())
        internal_valid_estimate = sum(
            int(M_d[index]) * infer_rates[str(index)] for index in range(N_BINS)
        )
    infer_memory = infer_combo.get("max_memory_reserved_bytes") if infer_combo else None
    inference_time_gate = (
        infer_combo is not None
        and infer_combo.get("status") in {"complete", "exceeded"}
        and validation_estimate is not None
        and validation_estimate <= MAX_VALIDATION_INFER_SECONDS
    )
    inference_memory_gate = infer_memory is not None and int(infer_memory) <= MAX_RESERVED_BYTES
    canary_pass = bool(canary.get("passed"))
    for policy in ("P16", "P8"):
        estimate = train_estimates[policy]
        train_memory = policy_detail[policy]["max_memory_reserved_bytes"]
        g1 = estimate is not None and estimate <= MAX_TRAIN_SECONDS
        g2 = inference_time_gate
        g3 = (
            train_memory is not None
            and int(train_memory) <= MAX_RESERVED_BYTES
            and inference_memory_gate
        )
        g4 = canary_pass
        policy_detail[policy]["gates"] = {
            "G1_train_epoch_le_16h": bool(g1),
            "G2_validation_inference_le_3h": bool(g2),
            "G3_reserved_le_32GiB": bool(g3),
            "G4_canary": bool(g4),
            "all_pass": bool(g1 and g2 and g3 and g4),
        }
    selected_policy = "P16" if policy_detail["P16"]["gates"]["all_pass"] else (
        "P8" if policy_detail["P8"]["gates"]["all_pass"] else None
    )
    gates = {
        "P16": policy_detail["P16"]["gates"],
        "P8": policy_detail["P8"]["gates"],
        "selected_training_policy": selected_policy,
        "G1_train_epoch_le_16h": bool(
            any(policy_detail[policy]["gates"]["G1_train_epoch_le_16h"] for policy in ("P16", "P8"))
        ),
        "G2_validation_inference_le_3h": bool(inference_time_gate),
        "G3_reserved_le_32GiB": bool(
            any(policy_detail[policy]["gates"]["G3_reserved_le_32GiB"] for policy in ("P16", "P8"))
        ),
        "G4_canary": canary_pass,
        "status": "feasibility_passed" if selected_policy is not None else "feasibility_gate_failed",
    }
    return {
        "status": gates["status"],
        "gates": gates,
        "policy_estimates": policy_detail,
        "inference_estimates": {
            "validation_rows_assumed": 111_947,
            "validation_inference_seconds_estimate": validation_estimate,
            "validation_inference_hours_estimate": (
                validation_estimate / 3600 if validation_estimate is not None else None
            ),
            "validation_estimate_assumption": "Training-train duration-bin proportions; Validation files were not read",
            "worst_bin_validation_seconds_reference_not_gate": worst_bin_validation_estimate,
            "internal_valid_rows": sum(int(x) for x in M_d),
            "internal_valid_inference_seconds_estimate": internal_valid_estimate,
        },
    }


def _verify_audio_headers(rows: Sequence[Row], audio_dir: Path) -> None:
    if any(part.casefold() == "validation" for part in audio_dir.parts):
        raise PreconditionError("organizer Validation audio path is prohibited")
    if audio_dir.name != "TS_서울_구급" or "Training" not in audio_dir.parts:
        raise PreconditionError("audio input must be the AI-Hub Training/TS_서울_구급 directory")
    max_end_by_call: dict[str, int] = {}
    for row in rows:
        if row.start_ms < 0 or row.end_ms <= row.start_ms:
            raise PreconditionError(f"invalid selected crop bounds: {row.key}")
        max_end_by_call[row.call_id] = max(max_end_by_call.get(row.call_id, 0), row.end_ms * 8)
    for call_id, max_end in max_end_by_call.items():
        path = audio_dir / f"{call_id}.wav"
        if not path.is_file():
            raise FileNotFoundError(f"missing Training audio: {path.name}")
        with wave.open(str(path), "rb") as handle:
            if (
                handle.getnchannels() != 1
                or handle.getsampwidth() != 2
                or handle.getframerate() != SAMPLE_RATE_8K
                or handle.getcomptype() != "NONE"
            ):
                raise PreconditionError(f"Training WAV format mismatch: {path.name}")
            if max_end > handle.getnframes():
                raise PreconditionError(f"selected crop exceeds WAV length: {path.name}")


def verify_preflight_report(path: Path, cuda_visible_devices: str) -> dict[str, str]:
    """Bind the reviewed, successful preflight report to the visible allocation."""
    if not path.is_file() or path.stat().st_size == 0:
        raise PreconditionError("fresh preflight.txt is missing or empty")
    report = path.read_text(encoding="utf-8", errors="strict")
    normalized = " ".join(report.split())
    lines = [line.strip() for line in report.splitlines()]
    if "PREFLIGHT_OK" not in lines or "PREFLIGHT_FAIL" in lines:
        raise PreconditionError("preflight report does not have an unambiguous PREFLIGHT_OK result")
    if "compute-apps none" not in normalized:
        raise PreconditionError("preflight report does not confirm an empty GPU compute-app inventory")
    resource_matches = re.findall(
        r"\bcores\s+(\d+)\s+load1\s+(\d+(?:\.\d+)?)\s+available\s+(\d+)GiB\b", report
    )
    task_matches = re.findall(r"현재\s+(\d+)\s+개(?=\s|\(|$)", report)
    if len(resource_matches) != 1 or len(task_matches) != 1:
        raise PreconditionError("preflight must report CPU cores/load, available memory, and concurrent task count")
    cores, load1, available_gib = int(resource_matches[0][0]), float(resource_matches[0][1]), int(resource_matches[0][2])
    concurrent_tasks = int(task_matches[0])
    if cores <= 0 or load1 > cores * PREFLIGHT_MAX_LOAD_PER_CORE:
        raise PreconditionError(f"preflight CPU load exceeds {PREFLIGHT_MAX_LOAD_PER_CORE:.1f} per core")
    if available_gib < PREFLIGHT_MIN_AVAILABLE_GIB:
        raise PreconditionError(f"preflight available memory is below {PREFLIGHT_MIN_AVAILABLE_GIB} GiB")
    if concurrent_tasks >= MAX_CONCURRENT_TASKS:
        raise PreconditionError(f"preflight reports {concurrent_tasks} existing tasks; limit is {MAX_CONCURRENT_TASKS}")
    required = (
        "PREFLIGHT_SELECTED_CUDA_VISIBLE_DEVICES",
        "PREFLIGHT_SELECTED_GPU_UUID",
        "PREFLIGHT_SELECTED_GPU_NAME",
    )
    values: dict[str, str] = {}
    for key in required:
        matches = [line.partition("=")[2].strip() for line in lines if line.startswith(f"{key}=")]
        if len(matches) != 1 or not matches[0]:
            raise PreconditionError(f"preflight report needs exactly one nonempty {key}")
        values[key] = matches[0]
    if values["PREFLIGHT_SELECTED_CUDA_VISIBLE_DEVICES"] != cuda_visible_devices:
        raise PreconditionError("preflight-selected CUDA_VISIBLE_DEVICES differs from the run environment")
    if "A100" not in values["PREFLIGHT_SELECTED_GPU_NAME"]:
        raise PreconditionError("preflight-selected GPU is not identified as A100")
    values["host_cpu_cores"] = str(cores)
    values["host_load1"] = str(load1)
    values["host_available_gib"] = str(available_gib)
    values["preexisting_task_count"] = str(concurrent_tasks)
    return values


def _verify_encoder_layer_signature(signature: inspect.Signature) -> list[str]:
    parameters = signature.parameters
    mask = parameters.get("attention_mask")
    has_kwargs = any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values())
    if mask is None and not has_kwargs:
        raise PreconditionError("installed WhisperEncoderLayer.forward lacks attention_mask support")
    if mask is not None and mask.kind == inspect.Parameter.POSITIONAL_ONLY:
        raise PreconditionError("installed WhisperEncoderLayer.forward makes attention_mask positional-only")
    unsupported_required = [
        item.name
        for item in parameters.values()
        if item.name not in {"self", "hidden_states", "attention_mask"}
        and item.kind in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          inspect.Parameter.KEYWORD_ONLY}
        and item.default is inspect.Parameter.empty
    ]
    if unsupported_required:
        raise PreconditionError(
            f"installed WhisperEncoderLayer.forward has unsupported required parameters: {unsupported_required}"
        )
    return list(parameters)


def verify_transformers_runtime_contract() -> dict[str, Any]:
    """Fail before snapshot loading if offline mode or the local wrapper API is incompatible."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import transformers
    from transformers.models.whisper.modeling_whisper import WhisperEncoderLayer

    signature = inspect.signature(WhisperEncoderLayer.forward)
    parameter_names = _verify_encoder_layer_signature(signature)
    return {
        "transformers_version": transformers.__version__,
        "whisper_encoder_layer_forward_signature": str(signature),
        "whisper_encoder_layer_forward_parameters": parameter_names,
        "hf_hub_offline": os.environ["HF_HUB_OFFLINE"],
        "transformers_offline": os.environ["TRANSFORMERS_OFFLINE"],
    }


def _environment_snapshot(
    device: Any, preflight_sha: str, runtime_contract: dict[str, Any]
) -> dict[str, Any]:
    import platform
    import torch

    properties = torch.cuda.get_device_properties(device)
    driver_probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    driver_versions = sorted({line.strip() for line in driver_probe.stdout.splitlines() if line.strip()})
    if not driver_versions:
        raise PreconditionError("nvidia-smi returned no NVIDIA driver version")
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": runtime_contract["transformers_version"],
        "transformers_runtime_contract": runtime_contract,
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "cuda_runtime": torch.version.cuda,
        "nvidia_driver_versions_visible_to_nvidia_smi": driver_versions,
        "cuda_matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": properties.name,
        "gpu_total_memory_bytes": int(properties.total_memory),
        "gpu_device_index": int(device.index),
        "cuda_device_count_visible": int(torch.cuda.device_count()),
        "cpu_count": os.cpu_count(),
        "preflight_sha256": preflight_sha,
    }


def _write_result(path: Path, value: dict[str, Any]) -> str:
    if path.exists() or Path(f"{path}.sha256").exists():
        raise FileExistsError(f"result is write-once: {path}")
    payload = canonical_json_bytes(value) + b"\n"
    atomic_write(path, payload, write_once=True)
    atomic_write(Path(f"{path}.sha256"), sidecar_bytes(path, sha256_bytes(payload)), write_once=True)
    return sha256_bytes(payload)


def run_benchmark(
    *,
    protocol_path: Path,
    training_audio_dir: Path,
    snapshot_dir: Path,
    status_path: Path,
    terminal_path: Path,
    result_path: Path,
    expected_code_sha256: Sequence[str],
) -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import gc
    import torch

    # Keep the precision path fixed from canaries through timing. TF32 can
    # select different convolution kernels for batch sizes 1 and 2 on Ampere.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    expected_status = ROOT / "tmp/m2_whisper_feasibility_20260923_v2/status.json"
    expected_terminal = ROOT / "tmp/m2_whisper_feasibility_20260923_v2/terminal.json"
    expected_result = ROOT / "outputs/m2_whisper_feasibility_20260923_v2/result.json"
    if status_path.resolve() != expected_status.resolve() or terminal_path.resolve() != expected_terminal.resolve():
        raise PreconditionError("status/terminal output paths differ from the sealed task")
    if result_path.resolve() != expected_result.resolve():
        raise PreconditionError("result output path differs from the sealed task")
    if status_path.exists() or terminal_path.exists() or result_path.exists() or Path(f"{result_path}.sha256").exists():
        raise FileExistsError("run status, terminal, or result already exists; automatic restart is prohibited")
    partial_root = status_path.parent
    if any(partial_root.glob("partial_*.json")):
        raise FileExistsError("partial run artifacts exist; automatic restart is prohibited")
    reporter = LiveObserver(status_path, terminal_path, partial_root / "run.log", "cuda:0")
    reporter.start()
    try:
        reporter.phase_start("verify", 1)
        preflight_path = partial_root / "preflight.txt"
        if not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise PreconditionError("CUDA_VISIBLE_DEVICES must match the fresh allocation preflight")
        preflight_info = verify_preflight_report(
            preflight_path, os.environ["CUDA_VISIBLE_DEVICES"]
        )
        preflight_age = time.time() - preflight_path.stat().st_mtime
        if preflight_age < 0 or preflight_age > 600:
            raise PreconditionError(f"preflight.txt is not fresh (age={preflight_age:.1f}s; max=600s)")
        runtime_contract = verify_transformers_runtime_contract()
        protocol, rows, code_hashes = verify_sealed_artifacts(protocol_path, expected_code_sha256)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise PreconditionError("CUDA device unavailable")
        device = torch.device("cuda:0")
        properties = torch.cuda.get_device_properties(device)
        total_gib = properties.total_memory / (1 << 30)
        if "A100" not in properties.name or not 36.0 <= total_gib <= 44.0:
            raise PreconditionError(
                f"expected isolated ~40-GiB A100 allocation; found {properties.name}, {total_gib:.2f} GiB"
            )
        if any(part.casefold() == "validation" for part in snapshot_dir.parts):
            raise PreconditionError("snapshot path cannot be inside organizer Validation")
        snapshot_files = protocol.get("snapshot_files_sha256")
        verify_snapshot_directory(snapshot_dir, snapshot_files)
        _verify_audio_headers(rows, training_audio_dir)
        preflight_sha = sha256_file(preflight_path)
        environment = _environment_snapshot(device, preflight_sha, runtime_contract)
        environment["preflight_selected_allocation"] = preflight_info
        reporter.phase_end("pre-run verification complete")

        reporter.phase_start("canary", 1)
        canary = run_gpu_canaries(snapshot_dir, snapshot_files, device)
        reporter.progress(1, detail="canary_complete" if canary.get("passed") else "canary_failed")
        reporter.phase_end("canary_complete" if canary.get("passed") else "canary_failed")
        combos: dict[str, dict[str, Any]] = {}
        selected_by_bin = {index: [row for row in rows if row.bin_id == index] for index in range(N_BINS)}
        ordered_rows = [row for index in range(N_BINS) for row in selected_by_bin[index]]
        if canary.get("passed"):
            for option in ("A", "B"):
                extractor = make_whisper_feature_extractor(snapshot_dir, option)
                for policy in ("P16", "P8"):
                    key = f"{option}_train_{policy}"
                    combos[key] = _train_combo(
                        option=option,
                        policy=policy,
                        rows=ordered_rows,
                        audio_dir=training_audio_dir,
                        snapshot_dir=snapshot_dir,
                        extractor=extractor,
                        device=device,
                        reporter=reporter,
                        partial_path=partial_root / f"partial_{key}.json",
                    )
                    del combos[key]["option"]
                    del combos[key]["mode"]
                key = f"{option}_infer_b16"
                combos[key] = _inference_combo(
                    option=option,
                    rows=ordered_rows,
                    audio_dir=training_audio_dir,
                    snapshot_dir=snapshot_dir,
                    extractor=extractor,
                    device=device,
                    reporter=reporter,
                    partial_path=partial_root / f"partial_{key}.json",
                )
                del combos[key]["option"]
                del combos[key]["mode"]
                del extractor
                gc.collect()
                torch.cuda.empty_cache()
        gate_report = evaluate_cost_gates(protocol, combos, canary)
        final_resource = resource_snapshot(device)
        result = {
            "schema_version": 2,
            "status": gate_report["status"],
            "metric_class": "feasibility_cost_only",
            "official_score": False,
            "accuracy_measured": False,
            "threshold_used": False,
            "protocol_sha256": protocol["protocol_sha256"],
            "rows_sha256": protocol["rows_sha256"],
            "selection_keys_sha256": protocol["selection_keys_sha256"],
            "excluded_duplicate_keys_sha256": protocol["excluded_duplicate_keys_sha256"],
            "snapshot_files_sha256": protocol["snapshot_files_sha256"],
            "code_sha256": code_hashes,
            "task_sha256": TASK_SHA256,
            "proposal_sha256": PROPOSAL_SHA256,
            "review_attestation": protocol["review_attestation"],
            "environment": environment,
            "canary": canary,
            "combos": combos,
            "cost_estimates": gate_report["inference_estimates"],
            "policy_estimates": gate_report["policy_estimates"],
            "gates": gate_report["gates"],
            "resource_after_run": final_resource,
            "training_population_rows": EXPECTED_TRAIN_ROWS,
            "sample_rows": N_BINS * SAMPLE_PER_BIN,
            "internal_valid_use": "duration counts only for cost estimate; no audio/model inference/score",
            "note": "All epoch/Validation times are estimates; no Validation files were read",
        }
        result_sha = _write_result(result_path, result)
        reporter.terminal(
            gate_report["status"],
            detail=f"result_sha256={result_sha}; selected_policy={gate_report['gates']['selected_training_policy']}",
        )
        return result
    except Exception as exc:
        try:
            status = "invalid" if isinstance(exc, (PreconditionError, ArtifactError, FileNotFoundError, FileExistsError)) else "crashed"
            partial_files = sorted(path.name for path in partial_root.glob("partial_*.json"))
            reporter.terminal(
                status,
                detail=(
                    f"{type(exc).__name__}: {exc}; partial_files={partial_files}\n"
                    f"{traceback.format_exc()}"
                ),
            )
        except Exception:
            pass
        raise


def _add_expected_sha_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--expected_code_sha256", nargs=2, required=True, metavar=("HARNESS", "TESTS"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    seal = subparsers.add_parser("seal", help="select and seal the Training-train cost sample")
    seal.add_argument("--split_manifest", type=Path, required=True)
    seal.add_argument("--training_label_dir", type=Path, required=True)
    seal.add_argument("--snapshot_manifest_protocol", type=Path, required=True)
    seal.add_argument("--output_dir", type=Path, required=True)
    _add_expected_sha_argument(seal)
    run = subparsers.add_parser("run", help="run the sealed GPU cost benchmark once")
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--training_audio_dir", type=Path, required=True)
    run.add_argument("--snapshot_dir", type=Path, required=True)
    run.add_argument("--status", type=Path, required=True)
    run.add_argument("--terminal", type=Path, required=True)
    run.add_argument("--result", type=Path, required=True)
    _add_expected_sha_argument(run)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "seal":
            expected_output = ROOT / "outputs/m2_whisper_feasibility_20260923_v2"
            if args.output_dir.resolve() != expected_output.resolve():
                raise PreconditionError("seal output path differs from the versioned task path")
            result = seal_from_directories(
                split_manifest=args.split_manifest,
                training_label_dir=args.training_label_dir,
                snapshot_manifest_protocol=args.snapshot_manifest_protocol,
                output_dir=args.output_dir,
                expected_code_sha256=args.expected_code_sha256,
            )
        else:
            result = run_benchmark(
                protocol_path=args.protocol,
                training_audio_dir=args.training_audio_dir,
                snapshot_dir=args.snapshot_dir,
                status_path=args.status,
                terminal_path=args.terminal,
                result_path=args.result,
                expected_code_sha256=args.expected_code_sha256,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
