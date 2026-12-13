"""Small, shared Mission 2 contracts for the Whisper experiment."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from numbers import Real
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

MISSION = 2
FIXED_DECISION_THRESHOLD = 0.5
VINC_SCHEMA_VERSION = 10
VINC_DEPLOYMENT_VARIANT = "M2_VINC_FIXED05_WRAP_SCHEMA5"
WHISPER_SINGLE_SCHEMA_VERSION = 11
WHISPER_SINGLE_DEPLOYMENT_VARIANT = "whisper_single_v1"
WHISPER_BLEND_SCHEMA_VERSION = 12
WHISPER_BLEND_DEPLOYMENT_VARIANT = "whisper_blend_v1"
WHISPER_MEDIUM_BLEND_SCHEMA_VERSION = 14
WHISPER_MEDIUM_BLEND_DEPLOYMENT_VARIANT = "whisper_medium_blend_v1"
WHISPER_MEDIUM_BLEND_RUN_VARIANT = "V3M"
WHISPER_MEDIUM_SOURCE = "openai/whisper-medium"
WHISPER_MEDIUM_REVISION = "abdf7c39ab9d0397620ccaea8974cc764cd0953e"
WHISPER_MEDIUM_MODEL_SHA256 = "62f73550fa6db24b0c6f6c5962bd0dae80fa644e93cde9cd9c3792971b47fd28"
WHISPER_MEDIUM_MODEL_BYTES = 3055544304
WHISPER_MEDIUM_CONFIG_SHA256 = "18706810eb740d1dc54d1db181358d5f8578600d0f449e51dfd4798c0223a1f5"
WHISPER_MEDIUM_PREPROCESSOR_SHA256 = "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666"
WHISPER_MEDIUM_INCUMBENT_V2_ZIP_SHA256 = "48e4b7f25343bcf250ce74816127bce233e2e985b15eadb9a215e3a55aa4fbe2"
WHISPER_SNAPSHOT_CONFIG_SHA256 = "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4"
WHISPER_SNAPSHOT_MODEL_SHA256 = "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"
SNAPSHOT_PREFIX_CANDIDATES = ("model.encoder.", "encoder.")
WHISPER_WINDOWS = ("A", "B")
WHISPER_SINGLE_RUN_VARIANTS = {"V1-A": "A", "V1-B": "B"}
WHISPER_BLEND_RUN_VARIANT = "V2"
WHISPER_SINGLE_PROTOCOL_MEMBER = "protocol/m2_whisper_single_v1_protocol.json"
WHISPER_BLEND_SPEC_MEMBER = "protocol/m2_whisper_blend_v1_spec.json"
WHISPER_MEDIUM_BLEND_SPEC_MEMBER = "protocol/m2_whisper_medium_blend_v1_spec.json"
NESTED_FRONTIER_MEMBER = "frontier/m2_frontier_v0.zip"
NESTED_FRONTIER_SHA256 = "7857777ab4a2c87214c16583d66cd273b902a380c37de252fc09c4f8dcdcba3c"
MODEL_SOURCE = "openai/whisper-small"
MODEL_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
SCORING_RUNTIME = "LHS A100 venv (measurement runtime; not claimed to be organizer runtime)"
ALLOWED_ATTN_IMPLEMENTATIONS = ("eager", "sdpa")
PAYLOAD_DTYPE = "float32"
CHECKPOINT_DIR_FORMAT = "m2_whisper_ckpt_dir_v1"
CHECKPOINT_DIR_FILES = ("encoder.safetensors", "head.safetensors", "checkpoint_meta.json")
TRAIN_SPLIT_MANIFEST_SHA256 = "4d22abc7ba651daf4a911c2bc93df3f4ba832dcc6f8f74835bee2374782044d0"
CANONICAL_VERSIONS = {"transformers": "5.8.1", "torch": "2.6.0"}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TORCH_LOCAL_SUFFIX_RE = re.compile(
    rf"^{re.escape(CANONICAL_VERSIONS['torch'])}\+[A-Za-z0-9][A-Za-z0-9.]*$"
)
NEW_SCHEMA_VARIANTS = {
    VINC_SCHEMA_VERSION: VINC_DEPLOYMENT_VARIANT,
    WHISPER_SINGLE_SCHEMA_VERSION: WHISPER_SINGLE_DEPLOYMENT_VARIANT,
    WHISPER_BLEND_SCHEMA_VERSION: WHISPER_BLEND_DEPLOYMENT_VARIANT,
    WHISPER_MEDIUM_BLEND_SCHEMA_VERSION: WHISPER_MEDIUM_BLEND_DEPLOYMENT_VARIANT,
}
VINC_SOURCE_SCHEMA_VERSION = 5
RESERVED_EXISTING_M2_SCHEMA = 9

WHISPER_SINGLE_MEMBERS_A = (
    "manifest.json",
    WHISPER_SINGLE_PROTOCOL_MEMBER,
    "whisper_A/config.json",
    "whisper_A/preprocessor_config.json",
    "whisper_A/encoder.safetensors",
    "whisper_A/head.safetensors",
)
WHISPER_SINGLE_MEMBERS_B = (
    "manifest.json",
    WHISPER_SINGLE_PROTOCOL_MEMBER,
    "whisper_B/config.json",
    "whisper_B/preprocessor_config.json",
    "whisper_B/encoder.safetensors",
    "whisper_B/head.safetensors",
)
WHISPER_BLEND_MEMBERS = (
    "manifest.json",
    WHISPER_BLEND_SPEC_MEMBER,
    "whisper_A/config.json",
    "whisper_A/preprocessor_config.json",
    "whisper_A/encoder.safetensors",
    "whisper_A/head.safetensors",
    "whisper_B/config.json",
    "whisper_B/preprocessor_config.json",
    "whisper_B/encoder.safetensors",
    "whisper_B/head.safetensors",
    NESTED_FRONTIER_MEMBER,
)
WHISPER_MEDIUM_BLEND_MEMBERS = (
    "manifest.json",
    WHISPER_MEDIUM_BLEND_SPEC_MEMBER,
    NESTED_FRONTIER_MEMBER,
    "whisper_A/config.json",
    "whisper_A/preprocessor_config.json",
    "whisper_A/encoder.safetensors",
    "whisper_A/head.safetensors",
    "whisper_B/config.json",
    "whisper_B/preprocessor_config.json",
    "whisper_B/encoder.safetensors",
    "whisper_B/head.safetensors",
    "whisper_M/config.json",
    "whisper_M/preprocessor_config.json",
    "whisper_M/encoder.safetensors",
    "whisper_M/head.safetensors",
)
VARIANT_NPZ_MEMBERS = {
    "V0": ("audio_name", "start_ms", "end_ms", "p_final", "p_w2v", "p_660hz_rich"),
    "V1-A": ("audio_name", "start_ms", "end_ms", "p_final", "p_A"),
    "V1-B": ("audio_name", "start_ms", "end_ms", "p_final", "p_B"),
    "V2": ("audio_name", "start_ms", "end_ms", "p_final", "p_ref", "p_A", "p_B"),
    "V3M": (
        "audio_name", "start_ms", "end_ms", "p_final", "p_ref", "p_A", "p_B", "p_M",
    ),
    "V3M-NOB": (
        "audio_name", "start_ms", "end_ms", "p_final", "p_ref", "p_A", "p_B", "p_M",
    ),
    "V3M-M": (
        "audio_name", "start_ms", "end_ms", "p_final", "p_ref", "p_A", "p_B", "p_M",
    ),
}
FRONTIER_DEPLOYMENT_VARIANT = "M2_W2V_PLUS_660HZ_RICH_DURATION_GATE_V1"
FRONTIER_ALLOWLIST_SCHEMA_VERSION = 1
VARIANT_MANIFEST_SCHEMA_VERSION = 1
FRONTIER_RUNTIME_SETTINGS = {
    "backend_module": "src.m2_w2v_660hz_ensemble_inference",
    "device": "cuda",
    "batch_size": 16,
    "w2v_batch_size": 8,
    "rich_batch_size": 16,
    "threads": 2,
    "autocast": "cuda_bfloat16",
    "seed": None,
}
WHISPER_MANIFEST_FIELDS_SINGLE = frozenset({
    "mission", "schema_version", "deployment_variant", "run_variant", "window",
    "model_source", "model_revision", "frontend_source_sha256", "applied_threshold",
    "threshold_rule", "deployment_batch_size", "scoring_runtime", "members",
    "protocol_member", "protocol_sha256", "encoder_state_schema_sha256",
    "attn_implementation", "payload_dtype", "training_source",
})
WHISPER_MANIFEST_FIELDS_BLEND = frozenset({
    "mission", "schema_version", "deployment_variant", "run_variant", "windows",
    "model_source", "model_revision", "frontend_source_sha256", "applied_threshold",
    "threshold_rule", "deployment_batch_size", "scoring_runtime", "members",
    "blend_spec_member", "blend_spec_sha256", "encoder_state_schema_sha256",
    "attn_implementation", "payload_dtype", "training_source",
    "nested_frontier_member", "nested_frontier_sha256",
})
WHISPER_MANIFEST_FIELDS_MEDIUM_BLEND = WHISPER_MANIFEST_FIELDS_BLEND | frozenset({
    "medium_model_source", "medium_model_revision", "medium_model_sha256",
    "medium_model_bytes", "medium_config_sha256", "medium_preprocessor_sha256",
    "medium_window", "medium_encoder_state_schema_sha256", "medium_training_source",
    "medium_epoch", "incumbent_v2_zip_sha256", "blend_formula", "blend_weights",
    "whisper_members",
})
WHISPER_MEDIUM_TRAINING_SOURCE_FIELDS = frozenset({
    "run_id", "medium_model_source", "medium_model_revision", "medium_model_sha256",
    "medium_model_bytes", "medium_config_sha256", "medium_preprocessor_sha256",
    "split_manifest_sha256", "training_train_call_count", "training_rows",
    "training_unique_timing_keys", "steps_per_epoch", "total_steps", "warmup_steps",
    "seed", "packer_seed", "packer_epoch_offset_rule", "additional_rng_seeds",
    "gradient_checkpointing", "checkpointed_layer_indices", "p5_benchmark_sha256",
    "epoch", "epoch_checkpoint_meta_sha256", "epoch_encoder_sha256", "epoch_head_sha256",
})


def whisper_medium_blend_spec_payload() -> dict[str, Any]:
    """Return the immutable M2 schema-14 blend specification."""
    return {
        "schema_version": 1,
        "run_variant": "V3M",
        "formula": "0.63*p_V0+0.37*mean(p_A,p_B,p_medium)",
        "mean_rule": "(p_A+p_B+p_M)/3.0 float64",
        "sources": {
            "p_V0": "p_ref", "p_A": "whisper_A", "p_B": "whisper_B",
            "p_medium": "whisper_M",
        },
        "p_ref_source": "p_ensemble",
        "weights": {"v0": 0.63, "whisper": 0.37},
        "whisper_members": ["A", "B", "M"],
        "medium_window": "B",
        "medium_epoch": 2,
        "incumbent_v2_zip_sha256": WHISPER_MEDIUM_INCUMBENT_V2_ZIP_SHA256,
        "threshold": 0.5,
        "threshold_rule": "p_final >= 0.5",
    }


def whisper_medium_no_b_spec_payload() -> dict[str, Any]:
    """Fixed no-B ablation of schema 14; the p_B diagnostic is retained in outputs."""
    return {
        "schema_version": 1,
        "run_variant": "V3M-NOB",
        "formula": "0.63*p_V0+0.37*mean(p_A,p_medium)",
        "mean_rule": "(p_A+p_M)/2.0 float64",
        "sources": {
            "p_V0": "p_ref", "p_A": "whisper_A", "p_B": "diagnostic_only",
            "p_medium": "whisper_M",
        },
        "p_ref_source": "p_ensemble",
        "weights": {"v0": 0.63, "p_A": 0.185, "p_B": 0.0, "p_M": 0.185},
        "whisper_members": ["A", "M"],
        "medium_window": "B",
        "medium_epoch": 2,
        "incumbent_v2_zip_sha256": WHISPER_MEDIUM_INCUMBENT_V2_ZIP_SHA256,
        "threshold": 0.5,
        "threshold_rule": "p_final >= 0.5",
    }


def whisper_medium_only_spec_payload() -> dict[str, Any]:
    """Fixed medium-only variant of schema 14; p_A/p_B diagnostics are retained in outputs."""
    return {
        "schema_version": 1,
        "run_variant": "V3M-M",
        "formula": "0.63*p_V0+0.37*p_medium",
        "mean_rule": "p_M float64",
        "sources": {
            "p_V0": "p_ref", "p_A": "diagnostic_only", "p_B": "diagnostic_only",
            "p_medium": "whisper_M",
        },
        "p_ref_source": "p_ensemble",
        "weights": {"v0": 0.63, "p_A": 0.0, "p_B": 0.0, "p_M": 0.37},
        "whisper_members": ["M"],
        "medium_window": "B",
        "medium_epoch": 2,
        "incumbent_v2_zip_sha256": WHISPER_MEDIUM_INCUMBENT_V2_ZIP_SHA256,
        "threshold": 0.5,
        "threshold_rule": "p_final >= 0.5",
    }


def schema_variant(schema_version: Any, deployment_variant: Any) -> str:
    """Validate and return a newly supported deployment variant."""
    if type(schema_version) is not int:
        raise ValueError("Mission 2 deployment schema_version must be an integer")
    schema = schema_version
    expected = NEW_SCHEMA_VARIANTS.get(schema)
    if expected is None:
        raise ValueError(f"unsupported Mission 2 deployment schema: {schema}")
    if deployment_variant != expected:
        raise ValueError(
            f"unrecognized schema-{schema} Mission 2 deployment variant: "
            f"{deployment_variant!r}"
        )
    return expected


def variant_manifest_payload(run_variant: str) -> dict[str, Any]:
    """Return the sealed row-probability contract for one approved run variant."""
    if run_variant not in VARIANT_NPZ_MEMBERS:
        raise ValueError(f"unsupported Mission 2 run_variant: {run_variant!r}")
    members = list(VARIANT_NPZ_MEMBERS[run_variant])
    probability_names = [name for name in members if name.startswith("p_")]
    definition = {
        "V0": "p_final := p_ensemble; p_w2v and p_660hz_rich are backend components",
        "V1-A": "p_final == p_A bitwise",
        "V1-B": "p_final == p_B bitwise",
        "V2": "p_final=(1.0-w)*p_ref+w*p_W in float64 fixed operation order",
        "V3M": "p_final=0.63*p_ref+0.37*mean(p_A,p_B,p_M) in float64 fixed operation order",
        "V3M-NOB": "p_final=0.63*p_ref+0.37*mean(p_A,p_M) in float64 fixed operation order; p_B diagnostic only",
        "V3M-M": "p_final=0.63*p_ref+0.37*p_M in float64 fixed operation order; p_A and p_B diagnostic only",
    }[run_variant]
    return {
        "schema_version": VARIANT_MANIFEST_SCHEMA_VERSION,
        "mission": MISSION,
        "run_variant": run_variant,
        "npz_members": members,
        "dtypes": {
            "audio_name": "unicode",
            "start_ms": "int64",
            "end_ms": "int64",
            **{name: "float64" for name in probability_names},
        },
        "probability_shape": "(row_count,)",
        "probability_range": [0.0, 1.0],
        "p_final_definition": definition,
        "threshold": FIXED_DECISION_THRESHOLD,
        "threshold_rule": "p_final >= 0.5",
    }


def validate_variant_manifest(value: Any, expected_run_variant: str | None = None) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError("variant manifest must be a JSON object")
    run_variant = value.get("run_variant")
    if expected_run_variant is not None and run_variant != expected_run_variant:
        raise ValueError("variant manifest run_variant mismatch")
    expected = variant_manifest_payload(run_variant)
    if value != expected:
        raise ValueError("variant manifest does not match the fixed v13 probability contract")
    return expected


def frontier_allowlist_payload(
    *, backend_sha256: str, adapter_sha256: str, dispatcher_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": FRONTIER_ALLOWLIST_SCHEMA_VERSION,
        "mission": MISSION,
        "zip_sha256": NESTED_FRONTIER_SHA256,
        "deployment_variant": FRONTIER_DEPLOYMENT_VARIANT,
        "backend_module": FRONTIER_RUNTIME_SETTINGS["backend_module"],
        "backend_sha256": backend_sha256,
        "adapter_sha256": adapter_sha256,
        "dispatcher_sha256": dispatcher_sha256,
        "runtime_settings": dict(FRONTIER_RUNTIME_SETTINGS),
        "npz_members": list(VARIANT_NPZ_MEMBERS["V0"]),
        "threshold": FIXED_DECISION_THRESHOLD,
    }


def validate_frontier_allowlist(value: Any) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError("frontier allowlist must be a JSON object")
    expected_fields = {
        "schema_version", "mission", "zip_sha256", "deployment_variant",
        "backend_module", "backend_sha256", "adapter_sha256", "dispatcher_sha256",
        "runtime_settings", "npz_members", "threshold",
    }
    if set(value) != expected_fields:
        raise ValueError("frontier allowlist fields differ from the fixed contract")
    if (value["schema_version"] != FRONTIER_ALLOWLIST_SCHEMA_VERSION
            or value["mission"] != MISSION
            or value["zip_sha256"] != NESTED_FRONTIER_SHA256
            or value["deployment_variant"] != FRONTIER_DEPLOYMENT_VARIANT
            or value["backend_module"] != FRONTIER_RUNTIME_SETTINGS["backend_module"]
            or value["runtime_settings"] != FRONTIER_RUNTIME_SETTINGS
            or value["npz_members"] != list(VARIANT_NPZ_MEMBERS["V0"])
            or value["threshold"] != FIXED_DECISION_THRESHOLD):
        raise ValueError("frontier allowlist violates the fixed V0 contract")
    for field in ("backend_sha256", "adapter_sha256", "dispatcher_sha256"):
        digest = value[field]
        if type(digest) is not str or not _SHA256_RE.fullmatch(digest):
            raise ValueError(f"invalid frontier allowlist {field}")
    return value


def validate_vinc_manifest_contract(manifest: dict[str, Any]) -> None:
    if not isinstance(manifest, dict):
        raise ValueError("V-INC manifest must be an object")
    schema_variant(manifest.get("schema_version"), manifest.get("deployment_variant"))
    if manifest["schema_version"] != VINC_SCHEMA_VERSION:
        raise ValueError("V-INC manifest schema must be 10")
    if manifest.get("mission") != MISSION:
        raise ValueError("V-INC manifest mission must be 2")
    if manifest.get("source_schema_version") != VINC_SOURCE_SCHEMA_VERSION:
        raise ValueError("V-INC source_schema_version must remain 5")
    if manifest.get("applied_threshold") != FIXED_DECISION_THRESHOLD:
        raise ValueError("V-INC applied_threshold must be exactly 0.5")
    if type(manifest.get("applied_threshold")) is not float:
        raise ValueError("V-INC applied_threshold must be a float")


def _is_sha256(value: Any) -> bool:
    return type(value) is str and _SHA256_RE.fullmatch(value) is not None


def _validate_training_source(value: Any, windows: tuple[str, ...]) -> None:
    if type(value) is not dict or set(value) != set(windows):
        raise ValueError(f"training_source must contain exactly windows {windows!r}")
    exact_item_fields = {
        "run_id", "epoch", "checkpoint_meta_sha256", "split_manifest_sha256"
    }
    for window in windows:
        item = value[window]
        if type(item) is not dict or set(item) != exact_item_fields:
            raise ValueError(f"training_source[{window!r}] has an invalid field set")
        if type(item["run_id"]) is not str or not item["run_id"]:
            raise ValueError(f"training_source[{window!r}].run_id must be non-empty")
        if type(item["epoch"]) is not int or item["epoch"] < 1:
            raise ValueError(f"training_source[{window!r}].epoch must be a positive integer")
        if not _is_sha256(item["checkpoint_meta_sha256"]):
            raise ValueError(f"training_source[{window!r}].checkpoint_meta_sha256 is invalid")
        if item["split_manifest_sha256"] != TRAIN_SPLIT_MANIFEST_SHA256:
            raise ValueError(f"training_source[{window!r}] split manifest SHA is not canonical")


def validate_whisper_manifest_contract(
    manifest: dict[str, Any], member_names: Sequence[str]
) -> None:
    if not isinstance(manifest, dict):
        raise ValueError("Whisper manifest must be an object")
    variant = schema_variant(manifest.get("schema_version"), manifest.get("deployment_variant"))
    schema = manifest["schema_version"]
    if schema == WHISPER_SINGLE_SCHEMA_VERSION:
        expected_fields = WHISPER_MANIFEST_FIELDS_SINGLE
        run_variant = manifest.get("run_variant")
        if run_variant not in WHISPER_SINGLE_RUN_VARIANTS:
            raise ValueError("whisper_single_v1 requires run_variant V1-A or V1-B")
        window = WHISPER_SINGLE_RUN_VARIANTS[run_variant]
        if manifest.get("window") != window:
            raise ValueError("single-window manifest window does not match run_variant")
        expected_members = (
            WHISPER_SINGLE_MEMBERS_A if window == "A" else WHISPER_SINGLE_MEMBERS_B
        )
        training_windows = (window,)
    elif schema == WHISPER_BLEND_SCHEMA_VERSION:
        expected_fields = WHISPER_MANIFEST_FIELDS_BLEND
        if manifest.get("run_variant") != WHISPER_BLEND_RUN_VARIANT:
            raise ValueError("whisper_blend_v1 requires run_variant V2")
        if manifest.get("windows") != ["A", "B"]:
            raise ValueError("whisper_blend_v1 windows must be exactly ['A','B']")
        expected_members = WHISPER_BLEND_MEMBERS
        training_windows = WHISPER_WINDOWS
    else:
        expected_fields = WHISPER_MANIFEST_FIELDS_MEDIUM_BLEND
        if manifest.get("run_variant") not in {WHISPER_MEDIUM_BLEND_RUN_VARIANT, "V3M-NOB", "V3M-M"}:
            raise ValueError("whisper_medium_blend_v1 requires run_variant V3M, V3M-NOB, or V3M-M")
        if manifest.get("windows") != ["A", "B", "M"]:
            raise ValueError("whisper_medium_blend_v1 windows must be exactly ['A','B','M']")
        expected_members = WHISPER_MEDIUM_BLEND_MEMBERS
        training_windows = WHISPER_WINDOWS
    if set(manifest) != expected_fields:
        raise ValueError(
            f"Whisper manifest fields differ: missing={sorted(expected_fields-set(manifest))!r}, "
            f"extra={sorted(set(manifest)-expected_fields)!r}"
        )
    if type(member_names) not in (tuple, list) or any(
        type(name) is not str or not name for name in member_names
    ):
        raise TypeError("member_names must be a tuple/list of non-empty strings")
    if len(member_names) != len(set(member_names)):
        raise ValueError("Whisper archive member names contain duplicates")
    if set(member_names) != set(expected_members):
        raise ValueError(
            f"Whisper archive member set differs: missing="
            f"{sorted(set(expected_members)-set(member_names))!r}, extra="
            f"{sorted(set(member_names)-set(expected_members))!r}"
        )
    if manifest.get("mission") != MISSION:
        raise ValueError("Whisper manifest mission must be 2")
    if type(manifest.get("mission")) is not int:
        raise ValueError("Whisper mission must be an integer")
    if type(manifest.get("deployment_batch_size")) is not int or manifest["deployment_batch_size"] != 16:
        raise ValueError("Whisper deployment_batch_size must be exactly 16")
    threshold = manifest.get("applied_threshold")
    if type(threshold) is not float or threshold != FIXED_DECISION_THRESHOLD:
        raise ValueError("Whisper applied_threshold must be exactly float 0.5")
    if manifest.get("threshold_rule") != "p_final >= 0.5":
        raise ValueError("Whisper threshold_rule must be 'p_final >= 0.5'")
    if manifest.get("model_source") != MODEL_SOURCE or manifest.get("model_revision") != MODEL_REVISION:
        raise ValueError("Whisper model source/revision mismatch")
    if type(manifest.get("scoring_runtime")) is not str or manifest["scoring_runtime"] != SCORING_RUNTIME:
        raise ValueError("Whisper scoring_runtime record mismatch")
    if manifest.get("payload_dtype") != PAYLOAD_DTYPE:
        raise ValueError("Whisper payload_dtype must be float32")
    if manifest.get("attn_implementation") not in ALLOWED_ATTN_IMPLEMENTATIONS:
        raise ValueError("Whisper attn_implementation must be eager or sdpa")
    for field in ("frontend_source_sha256", "encoder_state_schema_sha256"):
        if not _is_sha256(manifest.get(field)):
            raise ValueError(f"Whisper {field} must be 64 lowercase hexadecimal characters")
    members = manifest.get("members")
    expected_member_keys = set(expected_members) - {"manifest.json"}
    if type(members) is not dict or set(members) != expected_member_keys:
        raise ValueError("Whisper manifest members map has an invalid exact key set")
    if any(not _is_sha256(value) for value in members.values()):
        raise ValueError("Whisper manifest members values must be SHA-256 strings")
    _validate_training_source(manifest.get("training_source"), training_windows)
    if schema == WHISPER_SINGLE_SCHEMA_VERSION:
        if manifest.get("protocol_member") != WHISPER_SINGLE_PROTOCOL_MEMBER:
            raise ValueError("single-window protocol member mismatch")
        if not _is_sha256(manifest.get("protocol_sha256")):
            raise ValueError("protocol_sha256 must be a SHA-256 string")
        if manifest["protocol_sha256"] != members[WHISPER_SINGLE_PROTOCOL_MEMBER]:
            raise ValueError("protocol_sha256 does not match its member digest")
    else:
        if manifest.get("blend_spec_member") != WHISPER_BLEND_SPEC_MEMBER:
            expected_spec_member = (
                WHISPER_MEDIUM_BLEND_SPEC_MEMBER
                if schema == WHISPER_MEDIUM_BLEND_SCHEMA_VERSION
                else WHISPER_BLEND_SPEC_MEMBER
            )
            if manifest.get("blend_spec_member") != expected_spec_member:
                raise ValueError("blend spec member mismatch")
        expected_spec_member = (
            WHISPER_MEDIUM_BLEND_SPEC_MEMBER
            if schema == WHISPER_MEDIUM_BLEND_SCHEMA_VERSION
            else WHISPER_BLEND_SPEC_MEMBER
        )
        if manifest.get("blend_spec_member") != expected_spec_member:
            raise ValueError("blend spec member mismatch")
        if not _is_sha256(manifest.get("blend_spec_sha256")):
            raise ValueError("blend_spec_sha256 must be a SHA-256 string")
        if manifest["blend_spec_sha256"] != members[expected_spec_member]:
            raise ValueError("blend_spec_sha256 does not match its member digest")
        if manifest.get("nested_frontier_member") != NESTED_FRONTIER_MEMBER:
            raise ValueError("nested frontier member mismatch")
        if manifest.get("nested_frontier_sha256") != NESTED_FRONTIER_SHA256:
            raise ValueError("nested frontier digest does not match the sealed constant")
        if members.get(NESTED_FRONTIER_MEMBER) != NESTED_FRONTIER_SHA256:
            raise ValueError("nested frontier member digest does not match the sealed constant")
        if schema == WHISPER_MEDIUM_BLEND_SCHEMA_VERSION:
            _validate_medium_manifest_fields(manifest, members)


def _validate_medium_training_source(
    value: Any, member_map: dict[str, Any], *, expected_epoch: int = 2,
) -> None:
    if type(value) is not dict or set(value) != WHISPER_MEDIUM_TRAINING_SOURCE_FIELDS:
        raise ValueError("medium_training_source fields differ from the fixed schema")
    string_fields = (
        "run_id", "medium_model_source", "medium_model_revision", "medium_model_sha256",
        "medium_config_sha256", "medium_preprocessor_sha256", "split_manifest_sha256",
        "packer_epoch_offset_rule",
    )
    for field in string_fields:
        if type(value[field]) is not str or not value[field]:
            raise ValueError(f"medium_training_source[{field!r}] must be a non-empty string")
    if value["medium_model_source"] != WHISPER_MEDIUM_SOURCE:
        raise ValueError("medium training model source mismatch")
    if value["medium_model_revision"] != WHISPER_MEDIUM_REVISION:
        raise ValueError("medium training model revision mismatch")
    if value["medium_model_sha256"] != WHISPER_MEDIUM_MODEL_SHA256:
        raise ValueError("medium training model SHA mismatch")
    if value["medium_config_sha256"] != WHISPER_MEDIUM_CONFIG_SHA256:
        raise ValueError("medium training config SHA mismatch")
    if value["medium_preprocessor_sha256"] != WHISPER_MEDIUM_PREPROCESSOR_SHA256:
        raise ValueError("medium training preprocessor SHA mismatch")
    if value["split_manifest_sha256"] != TRAIN_SPLIT_MANIFEST_SHA256:
        raise ValueError("medium training split manifest SHA mismatch")
    if value["packer_epoch_offset_rule"] != "np.random.default_rng(PACKER_SEED + epoch)":
        raise ValueError("medium training packer rule mismatch")
    if not value["run_id"]:
        raise ValueError("medium training run_id must be non-empty")

    integer_values = {
        "medium_model_bytes": WHISPER_MEDIUM_MODEL_BYTES,
        "training_train_call_count": 23360,
        "training_rows": 711467,
        "training_unique_timing_keys": 711464,
        "steps_per_epoch": 44467,
        "total_steps": 88934,
        "warmup_steps": 1000,
        "seed": 20260923,
        "packer_seed": 20260923,
        "epoch": expected_epoch,
    }
    for field, expected in integer_values.items():
        if type(value[field]) is not int or value[field] != expected:
            raise ValueError(f"medium_training_source[{field!r}] must be exactly {expected}")
    if value["additional_rng_seeds"] != {} or type(value["additional_rng_seeds"]) is not dict:
        raise ValueError("additional_rng_seeds must be the empty object for this protocol")
    if type(value["gradient_checkpointing"]) is not bool:
        raise ValueError("gradient_checkpointing must be bool")
    expected_layers = list(range(24)) if value["gradient_checkpointing"] else []
    if value["checkpointed_layer_indices"] != expected_layers:
        raise ValueError("checkpointed_layer_indices disagree with gradient_checkpointing")
    if (type(value["checkpointed_layer_indices"]) is not list
            or any(type(index) is not int for index in value["checkpointed_layer_indices"])):
        raise ValueError("checkpointed_layer_indices must be a list of integers")
    for field in (
        "medium_model_sha256", "medium_config_sha256", "medium_preprocessor_sha256",
        "p5_benchmark_sha256", "epoch_checkpoint_meta_sha256", "epoch_encoder_sha256",
        "epoch_head_sha256",
    ):
        if not _is_sha256(value[field]):
            raise ValueError(f"medium_training_source[{field!r}] must be a SHA-256")
    if value["epoch_encoder_sha256"] != member_map["whisper_M/encoder.safetensors"]:
        raise ValueError("medium epoch encoder SHA differs from the ZIP member")
    if value["epoch_head_sha256"] != member_map["whisper_M/head.safetensors"]:
        raise ValueError("medium epoch head SHA differs from the ZIP member")


def _validate_medium_manifest_fields(manifest: dict[str, Any], members: dict[str, Any]) -> None:
    if manifest.get("run_variant") == "V3M-NOB":
        blend_fields = {
            "blend_formula": "0.63*p_V0+0.37*mean(p_A,p_medium)",
            "blend_weights": {"v0": 0.63, "p_A": 0.185, "p_B": 0.0, "p_M": 0.185},
            "whisper_members": ["A", "M"],
        }
    elif manifest.get("run_variant") == "V3M-M":
        blend_fields = {
            "blend_formula": "0.63*p_V0+0.37*p_medium",
            "blend_weights": {"v0": 0.63, "p_A": 0.0, "p_B": 0.0, "p_M": 0.37},
            "whisper_members": ["M"],
        }
    else:
        blend_fields = {
            "blend_formula": "0.63*p_V0+0.37*mean(p_A,p_B,p_medium)",
            "blend_weights": {"v0": 0.63, "whisper": 0.37},
            "whisper_members": ["A", "B", "M"],
        }
    fixed = {
        "medium_model_source": WHISPER_MEDIUM_SOURCE,
        "medium_model_revision": WHISPER_MEDIUM_REVISION,
        "medium_model_sha256": WHISPER_MEDIUM_MODEL_SHA256,
        "medium_config_sha256": WHISPER_MEDIUM_CONFIG_SHA256,
        "medium_preprocessor_sha256": WHISPER_MEDIUM_PREPROCESSOR_SHA256,
        "medium_window": "B",
        "medium_epoch": 2,
        "incumbent_v2_zip_sha256": WHISPER_MEDIUM_INCUMBENT_V2_ZIP_SHA256,
        **blend_fields,
        "windows": ["A", "B", "M"],
    }
    for field, expected in fixed.items():
        if manifest.get(field) != expected:
            raise ValueError(f"schema-14 manifest {field!r} differs from the fixed contract")
    if type(manifest.get("medium_model_bytes")) is not int or manifest["medium_model_bytes"] != WHISPER_MEDIUM_MODEL_BYTES:
        raise ValueError("schema-14 medium_model_bytes mismatch")
    if not _is_sha256(manifest.get("medium_encoder_state_schema_sha256")):
        raise ValueError("medium encoder schema digest must be a SHA-256")
    if members.get("whisper_M/config.json") != WHISPER_MEDIUM_CONFIG_SHA256:
        raise ValueError("medium config member SHA mismatch")
    if members.get("whisper_M/preprocessor_config.json") != WHISPER_MEDIUM_PREPROCESSOR_SHA256:
        raise ValueError("medium preprocessor member SHA mismatch")
    _validate_medium_training_source(manifest.get("medium_training_source"), members)
    medium = manifest["medium_training_source"]
    top_bindings = {
        "medium_model_source": "medium_model_source",
        "medium_model_revision": "medium_model_revision",
        "medium_model_sha256": "medium_model_sha256",
        "medium_model_bytes": "medium_model_bytes",
        "medium_config_sha256": "medium_config_sha256",
        "medium_preprocessor_sha256": "medium_preprocessor_sha256",
    }
    if any(manifest[top] != medium[nested] for top, nested in top_bindings.items()):
        raise ValueError("top-level and medium_training_source identities disagree")


def validate_medium_blend_manifest(
    manifest: dict[str, Any], member_names: Sequence[str], *,
    member_bytes: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    """Validate M2 schema-14 structure and, when supplied, exact blend-spec bytes."""
    if type(manifest) is not dict or manifest.get("schema_version") != WHISPER_MEDIUM_BLEND_SCHEMA_VERSION:
        raise ValueError("expected an M2 schema-14 Whisper-medium manifest")
    validate_whisper_manifest_contract(manifest, member_names)
    if member_bytes is None or WHISPER_MEDIUM_BLEND_SPEC_MEMBER not in member_bytes:
        raise ValueError("schema-14 blend spec bytes are required for full validation")
    spec_payload = {
        "V3M-NOB": whisper_medium_no_b_spec_payload,
        "V3M-M": whisper_medium_only_spec_payload,
    }.get(manifest.get("run_variant"), whisper_medium_blend_spec_payload)()
    expected = (json.dumps(spec_payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    actual = member_bytes[WHISPER_MEDIUM_BLEND_SPEC_MEMBER]
    if type(actual) is not bytes or actual != expected:
        raise ValueError("schema-14 blend spec content differs from its exact contract")
    return manifest


def fixed_decision_label(probability: Any) -> int | np.ndarray:
    """Apply the sole legal M2 decision rule: probability >= 0.5."""
    if isinstance(probability, Real):
        value = float(probability)
        if not math.isfinite(value):
            raise ValueError("decision probability must be finite")
        return int(value >= FIXED_DECISION_THRESHOLD)
    values = np.asarray(probability)
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("decision probabilities must be finite numeric values")
    return (values >= FIXED_DECISION_THRESHOLD).astype(np.uint8)


def _open_verified_regular_fd(path: str | os.PathLike[str]) -> tuple[int, os.stat_result]:
    """Open one no-follow, nonblocking regular-file descriptor for verified reads."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("path must be str or os.PathLike")
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK"):
        raise RuntimeError("platform lacks required O_NOFOLLOW/O_NONBLOCK flags")
    source = os.fspath(path)
    try:
        pre = os.lstat(source)
    except OSError as exc:
        raise ValueError(f"cannot stat verified input: {source!r}") from exc
    if not stat.S_ISREG(pre.st_mode):
        raise ValueError("verified input must be a regular file, not a symlink or special file")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_NOCTTY"):
        flags |= os.O_NOCTTY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        fd = os.open(source, flags)
    except OSError as exc:
        raise ValueError(f"cannot safely open verified input: {source!r}") from exc
    try:
        post = os.fstat(fd)
        if not stat.S_ISREG(post.st_mode):
            raise ValueError("verified input changed to a non-regular file during open")
        if (post.st_dev, post.st_ino) != (pre.st_dev, pre.st_ino):
            raise ValueError("verified input inode changed between lstat and open")
        return fd, post
    except BaseException:
        os.close(fd)
        raise


@dataclass(frozen=True)
class VerifiedWhisperConfig:
    config_bytes: bytes
    sha256: str
    source: str


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for key, value in pairs:
        if key in parsed:
            raise ValueError(f"duplicate JSON key: {key!r}")
        parsed[key] = value
    return parsed


def whisper_config_from_bytes(config_bytes: bytes) -> Any:
    if type(config_bytes) is not bytes:
        raise TypeError("config_bytes must be bytes")
    try:
        text = config_bytes.decode("utf-8", errors="strict")
        parsed = json.loads(text, object_pairs_hook=_reject_duplicate_json_keys)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Whisper config must be strict UTF-8 JSON") from exc
    if type(parsed) is not dict:
        raise ValueError("Whisper config JSON must be an object")
    from transformers import WhisperConfig

    decoder = getattr(WhisperConfig, "_decode_special_floats", None)
    if not callable(decoder):
        raise RuntimeError("installed WhisperConfig lacks _decode_special_floats")
    parsed = decoder(parsed)
    if type(parsed) is not dict:
        raise ValueError("decoded Whisper config must remain an object")
    return WhisperConfig.from_dict(parsed)


def read_verified_config_file(
    path: str | os.PathLike[str], *, expected_sha256: str
) -> VerifiedWhisperConfig:
    if type(expected_sha256) is not str or len(expected_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in expected_sha256
    ):
        raise ValueError("expected_sha256 must be 64 lowercase hexadecimal characters")
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("path must be str or os.PathLike")
    fd, initial_stat = _open_verified_regular_fd(path)
    try:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > initial_stat.st_size:
                raise ValueError("Whisper config grew while being read")
        config_bytes = b"".join(chunks)
        if total != initial_stat.st_size:
            raise ValueError("Whisper config size changed while being read")
        final_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(final_stat.st_mode)
            or (final_stat.st_dev, final_stat.st_ino)
            != (initial_stat.st_dev, initial_stat.st_ino)
            or final_stat.st_size != initial_stat.st_size
        ):
            raise ValueError("Whisper config identity changed while being read")
    finally:
        os.close(fd)
    actual_sha256 = hashlib.sha256(config_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Whisper config SHA mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    whisper_config_from_bytes(config_bytes)
    return VerifiedWhisperConfig(config_bytes, actual_sha256, os.fspath(path))


def verified_config_from_member_bytes(
    member_bytes: bytes, *, source: str, expected_sha256: str
) -> VerifiedWhisperConfig:
    if type(member_bytes) is not bytes:
        raise TypeError("member_bytes must be bytes")
    if type(source) is not str or not source:
        raise TypeError("source must be a non-empty string")
    if type(expected_sha256) is not str or len(expected_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in expected_sha256
    ):
        raise ValueError("expected_sha256 must be 64 lowercase hexadecimal characters")
    actual_sha256 = hashlib.sha256(member_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Whisper config member SHA mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    whisper_config_from_bytes(member_bytes)
    return VerifiedWhisperConfig(member_bytes, actual_sha256, source)


def build_whisper_encoder(
    verified_config: VerifiedWhisperConfig, attn_implementation: str, *, identity: str = "small"
) -> Any:
    if not isinstance(verified_config, VerifiedWhisperConfig):
        raise TypeError("verified_config must be VerifiedWhisperConfig")
    if hashlib.sha256(verified_config.config_bytes).hexdigest() != verified_config.sha256:
        raise ValueError("VerifiedWhisperConfig in-memory SHA mismatch")
    if attn_implementation not in {"eager", "sdpa"}:
        raise ValueError("attn_implementation must be eager or sdpa")
    if identity not in {"small", "medium"}:
        raise ValueError("Whisper encoder identity must be 'small' or 'medium'")
    config = whisper_config_from_bytes(verified_config.config_bytes)
    if identity == "medium":
        actual_geometry = (
            int(config.d_model), int(config.encoder_layers),
            int(config.encoder_attention_heads), int(config.max_source_positions),
        )
        expected_geometry = (1024, 24, 16, 1500)
        if (verified_config.sha256 != WHISPER_MEDIUM_CONFIG_SHA256
                or actual_geometry != expected_geometry):
            raise ValueError(
                "Whisper medium config identity mismatch: "
                f"expected_sha={WHISPER_MEDIUM_CONFIG_SHA256}, "
                f"expected_geometry={expected_geometry}, got_sha={verified_config.sha256}, "
                f"got_geometry={actual_geometry}"
            )
    config._attn_implementation = attn_implementation
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    encoder = WhisperEncoder(config)
    if getattr(encoder.config, "_attn_implementation", None) != attn_implementation:
        raise RuntimeError("WhisperEncoder attention implementation changed during construction")
    return encoder


def encoder_state_schema(encoder: Any) -> tuple[dict[str, tuple[list[int], str]], str]:
    schema: dict[str, tuple[list[int], str]] = {}
    for key, tensor in encoder.state_dict().items():
        if str(tensor.dtype) != "torch.float32":
            raise ValueError(f"Whisper encoder state must be float32: {key!r}")
        schema[key] = (list(tensor.shape), "F32")
    if not schema:
        raise ValueError("Whisper encoder state schema is empty")
    serializable = {key: [shape, dtype] for key, (shape, dtype) in schema.items()}
    payload = json.dumps(
        serializable, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return schema, hashlib.sha256(payload).hexdigest()


def _read_checkpoint_meta(path: Path, *, maximum_bytes: int = 1024 * 1024) -> tuple[bytes, dict[str, Any]]:
    """Read checkpoint metadata from one no-follow regular-file descriptor."""
    fd, initial_stat = _open_verified_regular_fd(path)
    try:
        size = initial_stat.st_size
        if type(size) is not int or size < 0 or size > maximum_bytes:
            raise ValueError("checkpoint_meta.json exceeds its bounded size")
        chunks: list[bytes] = []
        consumed = 0
        while consumed < size:
            chunk = os.read(fd, min(1024 * 1024, size - consumed))
            if not chunk:
                raise ValueError("short read from checkpoint_meta.json")
            chunks.append(chunk)
            consumed += len(chunk)
        if os.read(fd, 1):
            raise ValueError("checkpoint_meta.json grew while being read")
        final_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(final_stat.st_mode)
            or (final_stat.st_dev, final_stat.st_ino)
            != (initial_stat.st_dev, initial_stat.st_ino)
            or final_stat.st_size != size
        ):
            raise ValueError("checkpoint_meta.json identity or size changed")
    finally:
        os.close(fd)
    payload = b"".join(chunks)
    try:
        parsed = json.loads(
            payload.decode("utf-8", errors="strict"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("checkpoint_meta.json must be strict UTF-8 JSON") from exc
    if type(parsed) is not dict:
        raise ValueError("checkpoint_meta.json must contain an object")
    return payload, parsed


def _version_parts(value: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"(\d+)\.(\d+)(?:\.(\d+))?(?:[+._-].*)?", value)
    if match is None:
        raise ValueError(f"invalid package version string: {value!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)


def _validate_checkpoint_versions(
    metadata: dict[str, Any], expected_versions: dict[str, str] | None
) -> None:
    fields = {
        "transformers": "transformers_version",
        "torch": "torch_version",
        "safetensors": "safetensors_version",
    }
    if expected_versions is not None:
        if type(expected_versions) is not dict or set(expected_versions) != set(fields):
            raise ValueError("expected_versions must name transformers, torch, safetensors exactly")
        for package, field in fields.items():
            expected = expected_versions[package]
            if not isinstance(expected, str) or not expected:
                raise ValueError(f"expected version for {package} must be a non-empty string")
            if metadata.get(field) != str(expected):
                raise ValueError(
                    f"checkpoint {field} mismatch: got={metadata.get(field)!r}, expected={expected!r}"
                )
        return
    if metadata.get("transformers_version") != CANONICAL_VERSIONS["transformers"]:
        raise ValueError("checkpoint transformers version is not the canonical 5.8.1")
    torch_version = metadata.get("torch_version")
    if not isinstance(torch_version, str) or (
        torch_version != CANONICAL_VERSIONS["torch"]
        and _TORCH_LOCAL_SUFFIX_RE.fullmatch(torch_version) is None
    ):
        raise ValueError("checkpoint torch version is not the canonical 2.6.0")
    safetensors_version = metadata.get("safetensors_version")
    if type(safetensors_version) is not str:
        raise ValueError("checkpoint safetensors version must be a string")
    safe_major, safe_minor, _ = _version_parts(safetensors_version)
    if safe_major != 0 or safe_minor < 4:
        raise ValueError("checkpoint safetensors version must satisfy >=0.4,<1")


def _load_encoder_head(
    verified_config: VerifiedWhisperConfig,
    attn_implementation: str,
    encoder_path: Path,
    head_path: Path,
    expected_schema_sha256: str,
    expected_window: str,
    *,
    expected_encoder_sha256: str,
    expected_head_sha256: str,
    progress_callback: Any = None,
) -> Any:
    """Load exact, prefix-free encoder/head state through B6 readers."""
    from .m2_whisper_checkpoint import load_verified_safetensors_state

    if expected_window not in WHISPER_WINDOWS:
        raise ValueError("checkpoint window must be A or B")
    if not _is_sha256(expected_schema_sha256):
        raise ValueError("encoder_state_schema_sha256 is malformed")
    encoder = build_whisper_encoder(verified_config, attn_implementation)
    config = encoder.config
    for name in (
        "dropout",
        "attention_dropout",
        "activation_dropout",
        "encoder_layerdrop",
        "decoder_layerdrop",
    ):
        value = getattr(config, name, None)
        if type(value) not in (int, float) or float(value) != 0.0:
            raise ValueError(f"checkpoint Whisper config {name} must be zero")
    if getattr(config, "apply_spec_augment", None) is not False:
        raise ValueError("checkpoint Whisper config apply_spec_augment must be False")
    if float(getattr(encoder, "dropout", -1.0)) != 0.0 or float(
        getattr(encoder, "layerdrop", -1.0)
    ) != 0.0:
        raise ValueError("checkpoint Whisper encoder dropout/layerdrop must be zero")
    import torch.nn as nn

    if any(isinstance(module, nn.Dropout) and float(module.p) != 0.0 for module in encoder.modules()):
        raise ValueError("checkpoint Whisper encoder contains nonzero dropout")
    encoder_schema, actual_schema_sha256 = encoder_state_schema(encoder)
    if actual_schema_sha256 != expected_schema_sha256:
        raise ValueError(
            "checkpoint encoder schema SHA mismatch: "
            f"expected {expected_schema_sha256}, got {actual_schema_sha256}"
        )
    encoder_meta = {
        "format": "pt",
        "m2_payload": "whisper_encoder",
        "window": expected_window,
        "attn_implementation": attn_implementation,
        "model_revision": MODEL_REVISION,
    }
    encoder_state = load_verified_safetensors_state(
        encoder_path,
        expected_sha256=expected_encoder_sha256,
        expected_schema=encoder_schema,
        expected_metadata=encoder_meta,
        progress_callback=progress_callback,
    )
    missing, unexpected = encoder.load_state_dict(encoder_state.tensors, strict=True)
    if missing or unexpected:
        raise ValueError(f"checkpoint encoder strict-load mismatch: {missing=}, {unexpected=}")
    import torch

    for key, tensor in encoder_state.tensors.items():
        if not torch.equal(encoder.state_dict()[key], tensor):
            raise ValueError(f"checkpoint encoder bitwise round-trip failed: {key!r}")

    d_model = int(encoder.config.d_model)
    head_schema = {"weight": ([1, d_model], "F32"), "bias": ([1], "F32")}
    head_meta = {
        "format": "pt",
        "m2_payload": "whisper_head",
        "window": expected_window,
        "d_model": str(d_model),
    }
    head_state = load_verified_safetensors_state(
        head_path,
        expected_sha256=expected_head_sha256,
        expected_schema=head_schema,
        expected_metadata=head_meta,
        progress_callback=progress_callback,
    )
    import torch.nn as nn

    head = nn.Linear(d_model, 1)
    missing, unexpected = head.load_state_dict(head_state.tensors, strict=True)
    if missing or unexpected:
        raise ValueError(f"checkpoint head strict-load mismatch: {missing=}, {unexpected=}")
    for key, tensor in head_state.tensors.items():
        if not torch.equal(head.state_dict()[key], tensor):
            raise ValueError(f"checkpoint head bitwise round-trip failed: {key!r}")

    class _EncoderHead(nn.Module):
        def __init__(self, encoder_module: Any, head_module: Any):
            super().__init__()
            self.encoder = encoder_module
            self.head = head_module

    model = _EncoderHead(encoder, head)
    model.eval()
    return model


def load_checkpoint_dir(
    path: str | os.PathLike[str],
    *,
    verified_config: VerifiedWhisperConfig,
    expected_config_sha256: str,
    expected_versions: dict[str, str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Verify one immutable epoch directory, then load its model state."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("checkpoint path must be str or os.PathLike")
    if not isinstance(verified_config, VerifiedWhisperConfig):
        raise TypeError("verified_config must be VerifiedWhisperConfig")
    if not _is_sha256(expected_config_sha256):
        raise ValueError("expected_config_sha256 must be lowercase SHA-256")
    if (
        hashlib.sha256(verified_config.config_bytes).hexdigest() != verified_config.sha256
        or verified_config.sha256 != expected_config_sha256
    ):
        raise ValueError("verified config SHA does not match the expected config SHA")

    root = Path(path)
    try:
        root_stat = os.lstat(root)
    except OSError as exc:
        raise ValueError("checkpoint directory is missing") from exc
    if not stat.S_ISDIR(root_stat.st_mode) or stat.S_ISLNK(root_stat.st_mode):
        raise ValueError("checkpoint path must be a non-symlink directory")
    match = re.fullmatch(r"epoch([1-9][0-9]*)", root.name)
    if match is None:
        raise ValueError("checkpoint directory basename must match ^epoch[1-9][0-9]*$")
    expected_epoch = int(match.group(1))
    try:
        children = list(root.iterdir())
    except OSError as exc:
        raise ValueError("cannot enumerate checkpoint directory") from exc
    child_names = {child.name for child in children}
    if child_names != set(CHECKPOINT_DIR_FILES) or len(children) != len(CHECKPOINT_DIR_FILES):
        raise ValueError(
            f"checkpoint directory file set mismatch: "
            f"missing={sorted(set(CHECKPOINT_DIR_FILES)-child_names)!r}, "
            f"extra={sorted(child_names-set(CHECKPOINT_DIR_FILES))!r}"
        )
    for child in children:
        child_stat = os.lstat(child)
        if not stat.S_ISREG(child_stat.st_mode) or stat.S_ISLNK(child_stat.st_mode):
            raise ValueError(f"checkpoint member must be a regular non-symlink file: {child.name}")

    meta_bytes, metadata = _read_checkpoint_meta(root / "checkpoint_meta.json")
    expected_fields = {
        "format", "run_id", "epoch", "window", "step", "split_manifest_sha256",
        "attn_implementation", "encoder_sha256", "head_sha256", "transformers_version",
        "safetensors_version", "torch_version", "config_sha256",
        "encoder_state_schema_sha256",
    }
    if set(metadata) != expected_fields:
        raise ValueError(
            f"checkpoint metadata field mismatch: missing="
            f"{sorted(expected_fields-set(metadata))!r}, extra={sorted(set(metadata)-expected_fields)!r}"
        )
    if metadata["format"] != CHECKPOINT_DIR_FORMAT or metadata["epoch"] != expected_epoch:
        raise ValueError("checkpoint format/epoch does not match its directory")
    if type(metadata["epoch"]) is not int or type(metadata["step"]) is not int or metadata["step"] < 1:
        raise ValueError("checkpoint epoch/step fields must be positive integers")
    if type(metadata["run_id"]) is not str or not metadata["run_id"]:
        raise ValueError("checkpoint run_id must be a non-empty string")
    if metadata["window"] not in WHISPER_WINDOWS:
        raise ValueError("checkpoint window must be A or B")
    if metadata["split_manifest_sha256"] != TRAIN_SPLIT_MANIFEST_SHA256:
        raise ValueError("checkpoint split manifest SHA is not canonical")
    if metadata["attn_implementation"] not in ALLOWED_ATTN_IMPLEMENTATIONS:
        raise ValueError("checkpoint attention implementation is unsupported")
    for field in (
        "encoder_sha256", "head_sha256", "config_sha256", "encoder_state_schema_sha256"
    ):
        if not _is_sha256(metadata[field]):
            raise ValueError(f"checkpoint metadata {field} is malformed")
    if metadata["config_sha256"] != verified_config.sha256:
        raise ValueError("checkpoint config SHA differs from the supplied verified config")
    _validate_checkpoint_versions(metadata, expected_versions)

    model = _load_encoder_head(
        verified_config,
        metadata["attn_implementation"],
        root / "encoder.safetensors",
        root / "head.safetensors",
        metadata["encoder_state_schema_sha256"],
        metadata["window"],
        expected_encoder_sha256=metadata["encoder_sha256"],
        expected_head_sha256=metadata["head_sha256"],
    )
    identity = {
        "epoch": expected_epoch,
        "R": str(root),
        "encoder_sha256": metadata["encoder_sha256"],
        "head_sha256": metadata["head_sha256"],
        "checkpoint_meta_sha256": hashlib.sha256(meta_bytes).hexdigest(),
        "config_sha256": verified_config.sha256,
    }
    return model, identity
