"""Shared, rule-constrained runner for the four precommitted M1 experiments."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoFeatureExtractor

from src.audio import decode_wav
from src.finetune_m1 import Gender, MODEL, SAMPLE_RATE, caller_wave, split_chunks
from src.loaders import load_m1_training_target
from src.ssl_utils import MIN_XVECTOR_SAMPLES, prepare_ssl_batch


SELECTION_CALLS = 1_200
JUDGMENT_CALLS = 4_640
TOTAL_VALID_CALLS = SELECTION_CALLS + JUDGMENT_CALLS
FIXED_SPLIT_MANIFEST_SHA256 = (
    "4d22abc7ba651daf4a911c2bc93df3f4ba832dcc6f8f74835bee2374782044d0"
)

@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    epochs: int = 3
    lr_ssl: float = 1e-5
    lr_head: float = 1e-3
    freeze_feature_encoder: bool = True
    lr_conv: float | None = None
    layerwise_lr_decay: float | None = None
    pitch_semitones: float = 0.0
    aug_prob: float = 0.0
    pitch_backend: str = "none"
    focal_gamma: float | None = None


@dataclass(frozen=True)
class CallRecord:
    call: str
    target: int
    split: str
    path: Path


def binary_focal_loss_with_logits(
    logits: torch.Tensor, targets: torch.Tensor, gamma: float
) -> torch.Tensor:
    """Stable binary focal loss used only by the precommitted focal arm."""
    if not math.isfinite(float(gamma)) or float(gamma) < 0.0:
        raise ValueError("focal gamma must be finite and non-negative")
    logits32 = logits.float()
    targets32 = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits32, targets32, reduction="none")
    p_t = torch.exp(-bce)
    modulating = torch.pow((1.0 - p_t).clamp(0.0, 1.0), float(gamma))
    return (bce * modulating).mean()


def binary_label_smoothing_loss_with_logits(
    logits: torch.Tensor, targets: torch.Tensor, epsilon: float
) -> torch.Tensor:
    """Compute one stable binary BCE loss after fixed target smoothing."""
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or not 0.0 < epsilon < 0.5:
        raise ValueError("label-smoothing epsilon must be finite and in (0, 0.5)")
    logits32 = logits.float()
    targets32 = targets.float()
    if not torch.all(torch.isfinite(targets32)) or not torch.all(
        (targets32 == 0.0) | (targets32 == 1.0)
    ):
        raise ValueError("label-smoothing targets must be finite binary values")
    smoothed = targets32 * (1.0 - epsilon) + (1.0 - targets32) * epsilon
    return F.binary_cross_entropy_with_logits(logits32, smoothed, reduction="mean")


def _device(requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    return requested


def _fixed_split(split_manifest: Path) -> dict[str, str]:
    digest = hashlib.sha256(split_manifest.read_bytes()).hexdigest()
    if digest != FIXED_SPLIT_MANIFEST_SHA256:
        raise ValueError(
            "M1 split manifest differs from the one fixed for every mission: "
            f"{digest} != {FIXED_SPLIT_MANIFEST_SHA256}"
        )
    manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
    train = manifest.get("train")
    valid = manifest.get("valid")
    if (
        not isinstance(train, list) or not isinstance(valid, list)
        or len(train) != 23_360 or len(valid) != 5_840
        or len(set(train)) != len(train) or len(set(valid)) != len(valid)
        or set(train) & set(valid)
        or not all(isinstance(value, str) and value for value in train + valid)
    ):
        raise ValueError("fixed split manifest has an invalid schema or call partition")
    return {call: "train" for call in train} | {call: "valid" for call in valid}


def _bundle_records(bundle_dir: Path, split_manifest: Path) -> list[CallRecord]:
    expected_split = _fixed_split(split_manifest)
    manifests = sorted((bundle_dir / "manifests").glob("*.jsonl"))
    if not manifests:
        raise FileNotFoundError(f"no extracted M1 manifests under {bundle_dir}")
    rows = [json.loads(line) for path in manifests for line in path.read_text(encoding="utf-8").splitlines()]
    records = [
        CallRecord(str(row["call"]), int(row["target"]), str(row["split"]), bundle_dir / str(row["member"]))
        for row in rows
    ]
    if len(records) != 29_200 or len({record.call for record in records}) != len(records):
        raise ValueError(f"bundle must contain 29,200 unique calls, got {len(records)}")
    if any(record.target not in (0, 1) or record.split not in ("train", "valid") or not record.path.is_file() for record in records):
        raise ValueError("invalid extracted M1 bundle record")
    if set(record.call for record in records) != set(expected_split):
        raise ValueError("M1 bundle call IDs differ from the fixed split manifest")
    if any(record.split != expected_split[record.call] for record in records):
        raise ValueError("M1 bundle split labels differ from the fixed split manifest")
    return sorted(records, key=lambda item: item.call)


def _raw_records(label_dir: Path, audio_dir: Path, split_manifest: Path) -> list[CallRecord]:
    labels = sorted(label_dir.glob("*.json"), key=lambda path: path.name)
    expected_split = _fixed_split(split_manifest)
    records = []
    for path in labels:
        gender = load_m1_training_target(path)
        split = expected_split.get(path.stem, "")
        records.append(CallRecord(path.stem, int(gender == "F"), split, path))
    if len(records) != 29_200 or any(not record.split for record in records):
        raise ValueError("raw records/split manifest do not cover full Training")
    return records


def load_records(args: Any) -> tuple[list[CallRecord], Callable[[CallRecord], np.ndarray]]:
    separator_samples = getattr(args, "separator_samples", 0)
    if isinstance(separator_samples, bool) or not isinstance(separator_samples, int) or separator_samples < 0:
        raise ValueError("separator_samples must be a non-negative integer")
    if args.bundle_dir:
        if separator_samples:
            raise ValueError("separator_samples requires raw label/audio input; bundle waveforms have no span boundaries")
        records = _bundle_records(Path(args.bundle_dir), Path(args.split_manifest))
        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError("bundle input requires soundfile") from exc

        def waveform(record: CallRecord) -> np.ndarray:
            values, sample_rate = sf.read(record.path, dtype="float32", always_2d=False)
            if sample_rate != SAMPLE_RATE or values.ndim != 1 or not len(values):
                raise ValueError(f"invalid bundle waveform: {record.path}")
            return np.asarray(values, dtype=np.float32)
        return records, waveform
    if not args.label_dir or not args.audio_dir:
        raise ValueError("provide --bundle_dir or both --label_dir and --audio_dir")
    records = _raw_records(Path(args.label_dir), Path(args.audio_dir), Path(args.split_manifest))
    return records, lambda record: caller_wave(
        record.path, Path(args.audio_dir), separator_samples=separator_samples
    )


def resolve_pitch_backend(requested: str) -> str:
    if requested == "none":
        return requested
    if requested == "auto":
        return "librosa" if importlib.util.find_spec("librosa") is not None else "speed_resample"
    if requested == "librosa" and importlib.util.find_spec("librosa") is None:
        raise RuntimeError("--pitch_backend librosa requested but librosa is not installed")
    if requested not in ("librosa", "speed_resample"):
        raise ValueError(requested)
    return requested


def pitch_augment(
    waveform: np.ndarray,
    rng: np.random.Generator,
    semitones: float,
    probability: float,
    backend: str,
) -> np.ndarray:
    """Label-free symmetric augmentation; target cannot enter this signature."""
    values = np.asarray(waveform, dtype=np.float32)
    if semitones <= 0 or probability <= 0 or rng.random() >= probability:
        return values
    shift = semitones if rng.random() < 0.5 else -semitones
    if backend == "librosa":
        import librosa
        result = librosa.effects.pitch_shift(values, sr=SAMPLE_RATE, n_steps=shift)
    elif backend == "speed_resample":
        from scipy.signal import resample
        factor = 2.0 ** (shift / 12.0)
        result = resample(values, max(1, int(round(len(values) / factor))))
    else:
        raise ValueError(f"augmentation backend is not active: {backend}")
    return np.asarray(result, dtype=np.float32)


def _optimizer(model: Gender, config: ExperimentConfig) -> torch.optim.Optimizer:
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    groups: list[dict[str, Any]] = []
    assigned: set[int] = set()

    def add(parameters: list[nn.Parameter], lr: float, name: str) -> None:
        fresh = [parameter for parameter in parameters if id(parameter) not in assigned]
        if fresh:
            groups.append({"params": fresh, "lr": lr, "group_name": name})
            assigned.update(id(parameter) for parameter in fresh)

    head = [parameter for name, parameter in named if name.startswith("head.")]
    add(head, config.lr_head, "linear_head")
    if not config.freeze_feature_encoder:
        if config.lr_conv is None or config.lr_conv <= 0:
            raise ValueError("unfrozen feature encoder requires positive lr_conv")
        conv = [
            parameter for name, parameter in named
            if "wavlm.feature_extractor" in name or name.startswith("ssl.feature_extractor.")
        ]
        if not conv:
            raise RuntimeError("could not locate WavLM convolutional feature encoder")
        add(conv, config.lr_conv, "conv_feature_encoder")
    if config.layerwise_lr_decay is not None:
        if not 0 < config.layerwise_lr_decay <= 1:
            raise ValueError("layerwise_lr_decay must be in (0,1]")
        layer_pattern = re.compile(r"ssl\.(?:wavlm\.)?encoder\.layers\.(\d+)\.")
        maximum = int(model.ssl.config.num_hidden_layers) - 1
        for layer in range(maximum + 1):
            parameters = [parameter for name, parameter in named if (match := layer_pattern.search(name)) and int(match.group(1)) == layer]
            lr = config.lr_ssl * config.layerwise_lr_decay ** (maximum - layer)
            add(parameters, lr, f"encoder_layer_{layer}")
    remaining_ssl = [parameter for name, parameter in named if name.startswith("ssl.")]
    add(remaining_ssl, config.lr_ssl, "ssl_other")
    if assigned != {id(parameter) for _, parameter in named}:
        missing = [name for name, parameter in named if id(parameter) not in assigned]
        raise RuntimeError(f"optimizer omitted trainable parameters: {missing[:5]}")
    # group_name is retained in optimizer state/checkpoint metadata and ignored by AdamW.
    return torch.optim.AdamW(groups, weight_decay=0.01)


def _save_probabilities(
    path: Path, records: list[CallRecord], probabilities: np.ndarray,
    experiment_id: str, seed: int, model_sha256: str, config: ExperimentConfig,
    loss_contract: dict[str, Any] | None = None,
    fixed_samples_8k: int | None = None,
    batch_size: int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    sidecar = path.with_suffix(".sha256")
    if partial.exists():
        raise FileExistsError(f"stale probability cache partial exists: {partial}")
    values: dict[str, Any] = {
        "ids": np.asarray([record.call for record in records]),
        "target": np.asarray([record.target for record in records], dtype=np.uint8),
        "probability": np.asarray(probabilities, dtype=np.float64),
        "experiment_id": np.asarray(experiment_id),
        "seed": np.asarray(seed, dtype=np.int64),
        "model_sha256": np.asarray(model_sha256),
        "config_json": np.asarray(json.dumps(asdict(config), sort_keys=True)),
    }
    if loss_contract is not None:
        values["loss_contract_json"] = np.asarray(
            json.dumps(loss_contract, sort_keys=True)
        )
    if fixed_samples_8k is not None:
        values["fixed_samples_8k"] = np.asarray(fixed_samples_8k, dtype=np.int64)
    if batch_size is not None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("probability cache batch_size must be a positive integer")
        values["batch_size"] = np.asarray(batch_size, dtype=np.int64)

    if path.exists():
        if sidecar.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            expected_sidecar = f"{digest}  {path.name}\n"
            if sidecar.read_text(encoding="utf-8") != expected_sidecar:
                raise ValueError(f"probability cache sidecar differs: {sidecar}")
            raise FileExistsError(f"probability cache is write-once: {path}")
        # A process may have been interrupted after publishing the cache and
        # before publishing its sidecar.  Recover only when every serialized
        # field is exactly the result requested by this call.
        with np.load(path, allow_pickle=False) as existing:
            if set(existing.files) != set(values):
                raise ValueError(f"cache-only recovery fields differ: {path}")
            for name, expected in values.items():
                actual = np.asarray(existing[name])
                if actual.dtype.kind in "OUS" or np.asarray(expected).dtype.kind in "OUS":
                    if not np.array_equal(actual, np.asarray(expected)):
                        raise ValueError(f"cache-only recovery metadata differs: {name}")
                elif not np.array_equal(actual, np.asarray(expected)):
                    raise ValueError(f"cache-only recovery field differs: {name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        encoded = f"{digest}  {path.name}\n"
        sidecar_partial = sidecar.with_name(sidecar.name + ".partial")
        if sidecar_partial.exists():
            raise FileExistsError(
                f"stale probability sidecar partial exists: {sidecar_partial}"
            )
        with sidecar_partial.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        sidecar_partial.replace(sidecar)
        return

    with partial.open("xb") as handle:
        np.savez(
            handle,
            **values,
        )
        handle.flush()
        os.fsync(handle.fileno())
    partial.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    encoded = f"{digest}  {path.name}\n"
    if sidecar.exists():
        if sidecar.read_text(encoding="utf-8") != encoded:
            raise ValueError(f"probability cache sidecar already differs: {sidecar}")
        return
    sidecar_partial = sidecar.with_name(sidecar.name + ".partial")
    if sidecar_partial.exists():
        raise FileExistsError(f"stale probability sidecar partial exists: {sidecar_partial}")
    with sidecar_partial.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    sidecar_partial.replace(sidecar)
    try:
        directory_fd = os.open(str(path.parent), os.O_RDONLY)
    except OSError:
        directory_fd = None
    if directory_fd is not None:
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)



def predict_m1_probabilities(
    model: nn.Module,
    feature_extractor: Any,
    records: list[CallRecord],
    waveform: Callable[[CallRecord], np.ndarray],
    *,
    device: str,
    batch: int,
    chunk_samples: int,
    use_amp: bool = False,
    purpose: str = "inference",
    fixed_samples_8k: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Shared M1 deployment-equivalent chunk-logit aggregation path.

    Validation cache generation calls this function directly so training-time
    evaluation and post-training checkpoint selection cannot drift apart.
    """
    if batch < 1 or chunk_samples < 1:
        raise ValueError("batch and chunk_samples must be positive")
    if use_amp and device != "cuda":
        raise ValueError("M1 AMP inference is supported only on CUDA")
    was_training = model.training
    model.eval()
    probabilities = np.empty(len(records), dtype=np.float64)
    with torch.inference_mode():
        for index, record in enumerate(records):
            values = waveform(record)
            pieces = split_chunks(values, chunk_samples)
            scores = []
            for begin in range(0, len(pieces), batch):
                input_values, attention = prepare_ssl_batch(
                    pieces[begin:begin + batch], feature_extractor, device,
                    minimum_samples=MIN_XVECTOR_SAMPLES,
                    fixed_samples_8k=fixed_samples_8k,
                )
                with torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=use_amp
                ):
                    logits = model(input_values, attention)
                scores.append(logits.float().cpu().numpy())
            probabilities[index] = 1.0 / (
                1.0 + np.exp(-float(np.concatenate(scores).mean()))
            )
            if index == 0 or (index + 1) % 500 == 0:
                print(f"eval[{purpose}] {index + 1}/{len(records)}", flush=True)
            if progress_callback is not None and (index == 0 or (index + 1) % 50 == 0 or index + 1 == len(records)):
                progress_callback(index + 1, len(records))
    if was_training:
        model.train()
    if not np.all(np.isfinite(probabilities)):
        raise RuntimeError("M1 inference produced non-finite probabilities")
    return probabilities


def build_gender_from_args(args: Any, config: ExperimentConfig) -> Gender:
    """Construct the M1 model from an explicit pretrained directory or baseline.

    Keeping this tiny seam separate makes the default/candidate wiring
    testable without opening audio or loading a real transformer in a test.
    """
    return Gender(
        freeze_feature_encoder=config.freeze_feature_encoder,
        model_name=getattr(args, "model_name", MODEL),
    )


def model_identity_from_args(args: Any) -> dict[str, str]:
    """Identify the pretrained trunk independently of the fine-tune recipe."""
    model_name = str(getattr(args, "model_name", MODEL))
    root = Path(model_name)
    if not root.is_dir():
        return {"kind": "model_id", "model_name": model_name}
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"pretrained model directory contains no files: {root}")
    content = "".join(
        f"{path.relative_to(root).as_posix()}:{hashlib.sha256(path.read_bytes()).hexdigest()}\n"
        for path in files
    )
    return {
        "kind": "local_directory", "model_name": model_name,
        "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
    }


def recovery_matches(
    payload: Any,
    config: ExperimentConfig,
    seed: int,
    run_identity: Any,
    model_identity: dict[str, str],
    loss_contract: dict[str, Any] | None = None,
) -> bool:
    """Return whether a recovery checkpoint belongs to this exact trunk/run."""
    if not isinstance(payload, dict) or "state_dict" not in payload:
        return False
    payload_config = payload.get("config")
    expected_config = asdict(config)
    # Checkpoints created before focal_gamma was added have exactly one
    # historical omission.  Normalize only that optional key; every other
    # config field remains an exact-match requirement.
    if isinstance(payload_config, dict):
        if "focal_gamma" not in payload_config:
            payload_config = {**payload_config, "focal_gamma": None}
    if (payload_config != expected_config or
            int(payload.get("seed", -1)) != seed or
            payload.get("run_identity") != run_identity):
        return False
    if loss_contract is None:
        if payload.get("loss_contract") is not None:
            return False
    elif payload.get("loss_contract") != loss_contract:
        return False
    if "model_identity" not in payload:
        # Only pre-provenance baseline envelopes may be read.  An adapted
        # local directory never falls through this compatibility exception.
        return model_identity == {"kind": "model_id", "model_name": MODEL}
    return payload.get("model_identity") == model_identity


def recovery_uses_legacy_baseline_identity(payload: Any, model_identity: dict[str, str]) -> bool:
    """Whether a successful recovery relied on the narrow legacy exception."""
    return bool(
        isinstance(payload, dict) and "model_identity" not in payload and
        model_identity == {"kind": "model_id", "model_name": MODEL}
    )


def run_experiment(args: Any, requested: ExperimentConfig) -> dict[str, Any]:
    heartbeat_update = getattr(args, "heartbeat_update", None)
    if heartbeat_update is not None and not callable(heartbeat_update):
        raise TypeError("heartbeat_update must be callable")
    post_epoch_probe = bool(getattr(args, "post_epoch_probe", False))
    reevaluate_only = bool(getattr(args, "reevaluate_only", False))
    epoch_checkpoint_callback = getattr(args, "epoch_checkpoint_callback", None)
    if epoch_checkpoint_callback is not None and not callable(epoch_checkpoint_callback):
        raise TypeError("epoch_checkpoint_callback must be callable")
    model_factory = getattr(args, "model_factory", None)
    model_name = getattr(args, "model_name", MODEL)
    model_identity = model_identity_from_args(args)
    ssl_adaptation_preflight_sha256 = None
    ssl_adaptation_preflight = getattr(args, "ssl_adaptation_preflight", None)
    if model_identity.get("kind") == "local_directory":
        if ssl_adaptation_preflight is None:
            raise ValueError("local M1 model directory requires --ssl_adaptation_preflight before model load")
        from src.m1_ssl_da_downstream_preflight import load_downstream_preflight
        ssl_adaptation_preflight_sha256 = load_downstream_preflight(
            Path(ssl_adaptation_preflight), model_identity
        )["_sha256"]
    elif ssl_adaptation_preflight is not None:
        raise ValueError("--ssl_adaptation_preflight is valid only with a local adapted M1 model directory")
    legacy_model_identity_absent = False
    feature_extractor_id = getattr(args, "feature_extractor_id", model_name)
    feature_extractor_revision = getattr(args, "feature_extractor_revision", None)
    local_files_only = bool(getattr(args, "local_files_only", True))
    run_identity = getattr(args, "run_identity", None)
    use_amp = bool(getattr(args, "amp_fp16", False))
    use_gradient_checkpointing = bool(getattr(args, "gradient_checkpointing", False))
    benchmark = bool(getattr(args, "benchmark", False))
    emit_first_step = bool(getattr(args, "emit_first_step", False))
    if post_epoch_probe and reevaluate_only:
        raise ValueError("--post_epoch_probe and --reevaluate_only are mutually exclusive")
    if args.batch < 1 or args.accum < 1 or args.eval_calls != TOTAL_VALID_CALLS and not args.smoke:
        raise ValueError("gate experiments require --eval_calls 5840; positive batch/accum required")
    backend = resolve_pitch_backend(requested.pitch_backend)
    config = ExperimentConfig(**{**asdict(requested), "pitch_backend": backend})
    requested_loss_epsilon = getattr(args, "label_smoothing_epsilon", None)
    loss_contract: dict[str, Any] | None = None
    if requested_loss_epsilon is not None:
        requested_loss_epsilon = float(requested_loss_epsilon)
        if not math.isfinite(requested_loss_epsilon) or not 0.0 < requested_loss_epsilon < 0.5:
            raise ValueError("label-smoothing epsilon must be finite and in (0, 0.5)")
        loss_contract = {
            "name": "binary_bce_with_logits_label_smoothing",
            "epsilon": requested_loss_epsilon,
            "target_formula": "y*(1-epsilon)+(1-y)*epsilon",
            "reduction": "mean_over_one_call_level_batch",
        }
    if config.pitch_semitones and backend == "none":
        raise ValueError("pitch experiment requires an augmentation backend")
    if config.aug_prob and not 0 <= config.aug_prob <= 1:
        raise ValueError("aug_prob must be in [0,1]")
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = _device(args.device)
    if use_amp and device != "cuda":
        raise RuntimeError("AMP fp16 is locked to CUDA; P100 does not support bf16")
    records, waveform = load_records(args)
    train = [record for record in records if record.split == "train"]
    valid = [record for record in records if record.split == "valid"][:args.eval_calls]
    if len(train) != 23_360 or len(valid) != args.eval_calls:
        raise ValueError(f"fixed split mismatch: train={len(train)}, valid={len(valid)}")
    selection_valid = valid[:SELECTION_CALLS]
    judgment_valid = valid[SELECTION_CALLS:]
    if len(selection_valid) != SELECTION_CALLS or len(judgment_valid) != JUDGMENT_CALLS:
        raise ValueError("fixed valid split must be selection[:1200] + judgment[1200:5840]")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = args.out_dir / "_post_epoch_probe" if post_epoch_probe else args.out_dir
    if post_epoch_probe:
        # Never overwrite production artifacts or make a probe look gate-eligible.
        artifact_dir.mkdir(parents=True, exist_ok=False)
    model = (
        model_factory(config) if model_factory is not None
        else build_gender_from_args(args, config)
    ).to(device)
    if use_gradient_checkpointing:
        ssl_model = getattr(model, "ssl", None)
        if ssl_model is None or not hasattr(ssl_model, "gradient_checkpointing_enable"):
            raise RuntimeError("requested model does not expose gradient checkpointing")
        ssl_model.gradient_checkpointing_enable()
    feature_extractor = AutoFeatureExtractor.from_pretrained(
        feature_extractor_id,
        revision=feature_extractor_revision,
        local_files_only=local_files_only,
    )
    rng = np.random.default_rng(args.seed)
    chunk = int(args.chunk_seconds * SAMPLE_RATE)
    total_train_steps = math.ceil(len(train) / args.batch) * config.epochs
    step = 0
    if heartbeat_update is not None:
        heartbeat_update(phase="data_ready", completed=0, total=total_train_steps,
                         step=0, epoch=None)
    if heartbeat_update is not None:
        heartbeat_update(phase="training", completed=0, total=total_train_steps,
                         step=0, epoch=0)

    # The batch field is an opt-in schema extension for candidates whose
    # protocol explicitly binds cache batching.  Legacy M1 producers (for
    # example label-smoothing recovery artifacts) retain their exact field
    # set unless the runner opts in, so recovery remains backward compatible.
    cache_batch_size = args.batch if getattr(args, "cache_batch_contract", False) else None

    def evaluate(eval_records: list[CallRecord], purpose: str) -> tuple[float, np.ndarray]:
        def on_eval_progress(completed: int, total: int) -> None:
            if heartbeat_update is not None:
                heartbeat_update(
                    phase=f"eval:{purpose}", completed=total_train_steps,
                    total=total_train_steps, step=step, epoch=None,
                    eval_completed=completed, eval_total=total,
                )
        probabilities = predict_m1_probabilities(
            model,
            feature_extractor,
            eval_records,
            waveform,
            device=device,
            batch=args.batch,
            chunk_samples=chunk,
            use_amp=use_amp,
            purpose=purpose,
            fixed_samples_8k=getattr(args, "fixed_samples_8k", None),
            progress_callback=on_eval_progress if heartbeat_update is not None else None,
        )
        target = np.asarray([record.target for record in eval_records], dtype=np.uint8)
        return float(np.mean((probabilities >= 0.5) == target)), probabilities

    def load_epoch(path: Path) -> None:
        nonlocal legacy_model_identity_absent
        payload = torch.load(path, map_location="cpu")
        if not recovery_matches(
            payload, config, args.seed, run_identity, model_identity, loss_contract
        ):
            raise ValueError(f"checkpoint config/seed/model identity differs from this precommitted run: {path}")
        legacy_model_identity_absent = (
            legacy_model_identity_absent or
            recovery_uses_legacy_baseline_identity(payload, model_identity)
        )
        model.load_state_dict(payload["state_dict"], strict=True)

    def write_selection_metadata(
        best_epoch: int,
        selection_accuracy: float,
        status: str,
        selection_calls: int = SELECTION_CALLS,
        judgment_calls: int = JUDGMENT_CALLS,
    ) -> None:
        (artifact_dir / "best.json").write_text(json.dumps({
            "experiment": asdict(config), "seed": args.seed, "best_epoch": best_epoch,
            "selection_accuracy": selection_accuracy, "selection_calls": selection_calls,
            "judgment_calls": judgment_calls, "threshold": 0.5,
            "model_identity": model_identity,
            "ssl_adaptation_preflight_sha256": ssl_adaptation_preflight_sha256,
            "legacy_model_identity_absent": legacy_model_identity_absent,
            "loss_contract": loss_contract,
            "fixed_samples_8k": getattr(args, "fixed_samples_8k", None),
            "selection_slice": "fixed sorted valid[:1200]",
            "judgment_slice": "fixed sorted valid[1200:5840]",
            "status": status,
            "gate_eligible": not post_epoch_probe,
            "validation_use": "selection slice chooses epoch; disjoint judgment slice is used once for gate",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def finalize(
        best_epoch: int,
        selection_accuracy: float,
        final_records: list[CallRecord] | None = None,
        final_status: str = "complete",
    ) -> tuple[float, str]:
        evaluated = judgment_valid if final_records is None else final_records
        if heartbeat_update is not None:
            heartbeat_update(phase="judgment", completed=total_train_steps,
                             total=total_train_steps, step=total_train_steps,
                             epoch=best_epoch)
        best_path = artifact_dir / "best.pt"
        load_epoch(best_path)
        purpose = "judgment" if final_records is None else "post_epoch_probe/judgment"
        judgment_accuracy, probabilities = evaluate(evaluated, purpose)
        digest = hashlib.sha256(best_path.read_bytes()).hexdigest()
        _save_probabilities(
            artifact_dir / "best_valid.npz", evaluated, probabilities,
            config.experiment_id, args.seed, digest, config, loss_contract,
            fixed_samples_8k=getattr(args, "fixed_samples_8k", None),
            batch_size=cache_batch_size,
        )
        write_selection_metadata(
            best_epoch, selection_accuracy, final_status,
            selection_calls=2 if post_epoch_probe else SELECTION_CALLS,
            judgment_calls=len(evaluated),
        )
        del probabilities; gc.collect()
        return judgment_accuracy, digest

    if post_epoch_probe:
        # Real model/data path, but no fit: exercise the exact risky boundary
        # (checkpoint -> selection eval -> best copy/metadata -> reload ->
        # judgment eval/probability artifact) on two calls per disjoint slice.
        recovery = artifact_dir / "epoch0.pt"
        torch.save({
            "state_dict": model.state_dict(), "config": asdict(config),
            "seed": args.seed, "protocol_probe": True,
            "model_identity": model_identity,
            "ssl_adaptation_preflight_sha256": ssl_adaptation_preflight_sha256,
            **({"loss_contract": loss_contract} if loss_contract is not None else {}),
        }, recovery)
        selection_accuracy, probabilities = evaluate(
            selection_valid[:2], "post_epoch_probe/selection"
        )
        del probabilities
        shutil.copyfile(recovery, artifact_dir / "best.pt")
        write_selection_metadata(
            0, selection_accuracy, "probe_selection_complete_pending_judgment",
            selection_calls=2, judgment_calls=2,
        )
        judgment_accuracy, digest = finalize(
            0, selection_accuracy, judgment_valid[:2], "probe_complete_not_gate_eligible"
        )
        return {
            "status": "post_epoch_probe_complete_not_gate_eligible",
            "fit_performed": False, "selection_calls": 2, "judgment_calls": 2,
            "selection_accuracy": selection_accuracy,
            "judgment_accuracy": judgment_accuracy, "model_sha256": digest,
            "artifact_dir": str(artifact_dir), "model_identity": model_identity,
            "ssl_adaptation_preflight_sha256": ssl_adaptation_preflight_sha256,
            "legacy_model_identity_absent": legacy_model_identity_absent,
            "loss_contract": loss_contract,
        }

    if reevaluate_only:
        recovery_root = Path(getattr(args, "recovery_source_dir", args.out_dir))
        best = -1.0; best_epoch = -1; reevaluation_started = time.monotonic()
        for epoch in range(config.epochs):
            recovery = recovery_root / f"epoch{epoch}.pt"
            if not recovery.is_file():
                raise FileNotFoundError(f"missing epoch checkpoint for reevaluation: {recovery}")
            load_epoch(recovery)
            accuracy, probabilities = evaluate(selection_valid, f"selection/epoch{epoch}")
            del probabilities
            print(f"epoch={epoch} selection_accuracy={accuracy:.6f}", flush=True)
            if accuracy > best:
                best = accuracy; best_epoch = epoch
        shutil.copyfile(
            recovery_root / f"epoch{best_epoch}.pt", args.out_dir / "best.pt"
        )
        write_selection_metadata(best_epoch, best, "selection_complete_pending_judgment")
        judgment_accuracy, digest = finalize(best_epoch, best)
        return {
            "status": "reevaluation_complete", "experiment": asdict(config), "seed": args.seed,
            "best_epoch": best_epoch, "selection_accuracy": best,
            "judgment_accuracy": judgment_accuracy, "model_sha256": digest,
            "out_dir": str(args.out_dir), "model_identity": model_identity,
            "ssl_adaptation_preflight_sha256": ssl_adaptation_preflight_sha256,
            "legacy_model_identity_absent": legacy_model_identity_absent,
            "loss_contract": loss_contract,
            "elapsed_seconds": time.monotonic() - reevaluation_started,
        }

    optimizer = _optimizer(model, config)
    if config.focal_gamma is None and loss_contract is None:
        def compute_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return F.binary_cross_entropy_with_logits(logits, targets)
    elif config.focal_gamma is not None and loss_contract is None:
        def compute_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return binary_focal_loss_with_logits(logits, targets, config.focal_gamma)
    elif config.focal_gamma is None and loss_contract is not None:
        def compute_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return binary_label_smoothing_loss_with_logits(
                logits, targets, loss_contract["epsilon"]
            )
    else:
        raise ValueError("focal loss and label smoothing cannot be active together")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def train_microbatch(group: list[CallRecord], rng_: np.random.Generator) -> float | None:
        waves: list[np.ndarray] = []
        targets: list[float] = []
        for record in group:
            values = waveform(record)
            if len(values) < 800:
                raise RuntimeError(
                    f"caller waveform is below the common 800-sample floor: {record.call}"
                )
            start = 0 if len(values) <= chunk else int(rng_.integers(0, len(values) - chunk))
            crop = values[start:start + chunk]
            crop = (
                pitch_augment(crop, rng_, config.pitch_semitones, config.aug_prob, backend)
                if config.pitch_semitones else crop
            )
            waves.append(crop)
            targets.append(float(record.target))
        if not waves:
            return None
        input_values, attention = prepare_ssl_batch(
            waves, feature_extractor, device, minimum_samples=MIN_XVECTOR_SAMPLES,
            fixed_samples_8k=getattr(args, "fixed_samples_8k", None),
        )
        target_tensor = torch.tensor(targets, dtype=torch.float32, device=device)
        # A candidate may enter this closure after a full inference replay.
        # ``model.train()`` alone does not restore an outer inference/no-grad
        # guard, so explicitly disable inference mode and enable autograd for
        # the whole forward/loss/backward transaction.  The opt-in is false on
        # all incumbent paths, preserving their historical context behavior.
        with ExitStack() as training_context:
            if getattr(args, "force_train_mode_each_epoch", False):
                training_context.enter_context(torch.inference_mode(False))
                training_context.enter_context(torch.enable_grad())
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = compute_loss(model(input_values, attention), target_tensor) / args.accum
            scaler.scale(loss).backward()
        return float(loss.detach().float().item() * args.accum)

    def optimizer_step(accumulated_microbatches: int) -> None:
        if not 1 <= accumulated_microbatches <= args.accum:
            raise ValueError("invalid accumulated microbatch count")
        scaler.unscale_(optimizer)
        if accumulated_microbatches != args.accum:
            correction = args.accum / accumulated_microbatches
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(correction)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    if benchmark:
        warmup = int(getattr(args, "benchmark_warmup_steps", 5))
        measured = int(getattr(args, "benchmark_train_steps", 30))
        eval_count = int(getattr(args, "benchmark_eval_calls", 40))
        if warmup < 1 or measured < 1 or not 1 <= eval_count <= len(valid):
            raise ValueError("invalid benchmark warmup/train/eval counts")
        order = rng.permutation(len(train))
        needed = warmup + measured
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        measured_start = None
        completed = 0
        for begin in range(0, len(order), args.batch):
            group = [train[int(index)] for index in order[begin:begin + args.batch]]
            loss_value = train_microbatch(group, rng)
            if loss_value is None:
                continue
            pending += 1
            completed += 1
            if pending == args.accum:
                optimizer_step(pending)
                pending = 0
            if completed == warmup:
                if device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                measured_start = time.monotonic()
            if completed > warmup:
                print(f"benchmark step={completed - warmup}/{measured} loss={loss_value:.5f}", flush=True)
            if completed >= needed:
                break
        if completed < needed or measured_start is None:
            raise RuntimeError("not enough usable training batches for benchmark")
        if pending:
            optimizer_step(pending)
        if device == "cuda":
            torch.cuda.synchronize()
        train_seconds = time.monotonic() - measured_start
        model.eval()
        if device == "cuda":
            torch.cuda.synchronize()
        eval_started = time.monotonic()
        benchmark_indices = np.linspace(0, len(valid) - 1, num=eval_count, dtype=np.int64)
        benchmark_records = [valid[int(index)] for index in benchmark_indices]
        _, benchmark_probabilities = evaluate(benchmark_records, "benchmark_throughput_only")
        del benchmark_probabilities
        if device == "cuda":
            torch.cuda.synchronize()
        eval_seconds = time.monotonic() - eval_started
        microsteps_per_epoch = math.ceil(len(train) / args.batch)
        projected_train_seconds = train_seconds / measured * microsteps_per_epoch * config.epochs
        projected_eval_calls = SELECTION_CALLS * config.epochs + JUDGMENT_CALLS
        projected_eval_seconds = eval_seconds / eval_count * projected_eval_calls
        peak_memory = int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
        return {
            "status": "benchmark_complete_no_accuracy_disclosed",
            "device": device,
            "amp_fp16": use_amp,
            "gradient_checkpointing": use_gradient_checkpointing,
            "micro_batch": args.batch,
            "gradient_accumulation": args.accum,
            "measured_train_microsteps": measured,
            "train_microsteps_per_second": measured / train_seconds,
            "optimizer_steps_per_second": measured / train_seconds / args.accum,
            "measured_eval_calls": eval_count,
            "eval_sample_rule": "evenly spaced indices over fixed sorted valid[:5840]",
            "eval_calls_per_second": eval_count / eval_seconds,
            "projected_training_seconds": projected_train_seconds,
            "projected_selection_plus_judgment_seconds": projected_eval_seconds,
            "projected_total_seconds": projected_train_seconds + projected_eval_seconds,
            "projected_total_hours": (projected_train_seconds + projected_eval_seconds) / 3600.0,
            "cuda_peak_memory_bytes": peak_memory,
            "judgment_statistics_disclosed": False,
            "model_identity": model_identity,
            "ssl_adaptation_preflight_sha256": ssl_adaptation_preflight_sha256,
            "legacy_model_identity_absent": legacy_model_identity_absent,
            "loss_contract": loss_contract,
        }

    best = -1.0; best_epoch = -1; started = time.monotonic()
    for epoch in range(config.epochs):
        # Candidate runners that perform full inference between epochs may
        # explicitly request restoration of training mode.  The incumbent
        # path leaves this opt-in flag unset, preserving its historical flow.
        if getattr(args, "force_train_mode_each_epoch", False):
            model.train()
            # Also restore the thread-local autograd guard.  This is normally
            # already enabled outside predict_m1_probabilities' inference
            # context, but an interrupted/nested inference context must never
            # turn a candidate's next loss into a detached tensor.
            torch.set_grad_enabled(True)
        order = rng.permutation(len(train)); pending = 0; optimizer.zero_grad(set_to_none=True)
        for begin in range(0, len(order), args.batch):
            group = [train[int(index)] for index in order[begin:begin + args.batch]]
            loss_value = train_microbatch(group, rng)
            if loss_value is None:
                continue
            pending += 1; step += 1
            if pending == args.accum:
                optimizer_step(pending); pending = 0
            if step % 50 == 0 or emit_first_step and step == 1:
                print(f"epoch={epoch} step={step} loss={loss_value:.5f}", flush=True)
                if heartbeat_update is not None:
                    heartbeat_update(phase="training", completed=step,
                                     total=total_train_steps, step=step, epoch=epoch)
            if args.smoke and step >= args.smoke:
                return {"status": "smoke_complete", "steps": step, "experiment": asdict(config), "device": device,
                        "model_identity": model_identity,
                        "ssl_adaptation_preflight_sha256": ssl_adaptation_preflight_sha256,
                        "legacy_model_identity_absent": legacy_model_identity_absent,
                        "loss_contract": loss_contract}
        if pending:
            optimizer_step(pending)
        if heartbeat_update is not None:
            heartbeat_update(
                phase="selection",
                completed=step,
                total=total_train_steps,
                step=step,
                epoch=epoch,
            )
        recovery = args.out_dir / f"epoch{epoch}.pt"
        checkpoint = {"state_dict": model.state_dict(), "config": asdict(config), "seed": args.seed,
                      "model_identity": model_identity,
                      "ssl_adaptation_preflight_sha256": ssl_adaptation_preflight_sha256,
                      "fixed_samples_8k": getattr(args, "fixed_samples_8k", None)}
        if loss_contract is not None:
            checkpoint["loss_contract"] = loss_contract
        if run_identity is not None:
            checkpoint["run_identity"] = run_identity
        torch.save(checkpoint, recovery)
        # Long-running workers may disappear during the following selection
        # evaluation.  A caller-provided hook can durably sync the recovery
        # checkpoint before entering that risky boundary.
        if epoch_checkpoint_callback is not None:
            epoch_checkpoint_callback(epoch, recovery)
        accuracy, probabilities = evaluate(selection_valid, f"selection/epoch{epoch}")
        epoch_valid_cache_dir = getattr(args, "epoch_valid_cache_dir", None)
        if epoch_valid_cache_dir is not None:
            epoch_valid_cache_dir = Path(epoch_valid_cache_dir)
            epoch_valid_cache_dir.mkdir(parents=True, exist_ok=True)
            recovery_sha = hashlib.sha256(recovery.read_bytes()).hexdigest()
            _save_probabilities(
                epoch_valid_cache_dir / f"epoch{epoch}_selection.npz",
                selection_valid, probabilities, config.experiment_id, args.seed,
                recovery_sha, config, loss_contract,
                fixed_samples_8k=getattr(args, "fixed_samples_8k", None),
                batch_size=cache_batch_size,
            )
            judgment_accuracy, judgment_probabilities = evaluate(
                judgment_valid, f"judgment/epoch{epoch}"
            )
            _save_probabilities(
                epoch_valid_cache_dir / f"epoch{epoch}_judgment.npz",
                judgment_valid, judgment_probabilities, config.experiment_id, args.seed,
                recovery_sha, config, loss_contract,
                fixed_samples_8k=getattr(args, "fixed_samples_8k", None),
                batch_size=cache_batch_size,
            )
            del judgment_probabilities
            full_accuracy, full_probabilities = evaluate(
                valid, f"full_internal_valid/epoch{epoch}"
            )
            _save_probabilities(
                epoch_valid_cache_dir / f"epoch{epoch}_full.npz",
                valid, full_probabilities, config.experiment_id, args.seed,
                recovery_sha, config, loss_contract,
                fixed_samples_8k=getattr(args, "fixed_samples_8k", None),
                batch_size=cache_batch_size,
            )
            del full_probabilities
            print(
                f"epoch={epoch} epoch_cache_judgment={judgment_accuracy:.6f} "
                f"epoch_cache_full={full_accuracy:.6f}", flush=True
            )
        print(f"epoch={epoch} selection_accuracy={accuracy:.6f}", flush=True)
        if heartbeat_update is not None:
            heartbeat_update(phase="training", completed=step,
                             total=total_train_steps, step=step, epoch=epoch)
        if accuracy > best:
            best = accuracy; best_epoch = epoch
            shutil.copyfile(recovery, args.out_dir / "best.pt")
            write_selection_metadata(best_epoch, best, "selection_complete_pending_judgment")
        del probabilities; gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
    judgment_accuracy, digest = finalize(best_epoch, best)
    full_valid_summary: dict[str, Any] | None = None
    if getattr(args, "full_valid_eval", False):
        if heartbeat_update is not None:
            heartbeat_update(phase="full_valid", completed=total_train_steps,
                             total=total_train_steps, step=total_train_steps,
                             epoch=best_epoch)
        # Candidate-only replay: materialize all fixed internal-valid
        # probabilities after checkpoint selection so a caller can compute a
        # complete classwise prefilter without mixing legacy slices.
        load_epoch(args.out_dir / "best.pt")
        full_accuracy, full_probabilities = evaluate(valid, "full_internal_valid")
        full_cache = args.out_dir / "full_valid.npz"
        _save_probabilities(
            full_cache, valid, full_probabilities, config.experiment_id, args.seed,
            digest, config, loss_contract,
            fixed_samples_8k=getattr(args, "fixed_samples_8k", None),
            batch_size=cache_batch_size,
        )
        full_target = np.asarray([record.target for record in valid], dtype=np.uint8)
        full_prediction = (full_probabilities >= 0.5).astype(np.uint8)
        full_valid_summary = {
            "full_valid_accuracy": full_accuracy,
            "full_valid_correct": int(np.sum(full_prediction == full_target)),
            "full_valid_calls": len(valid),
            "full_valid_cache": str(full_cache),
            "full_valid_cache_sha256": hashlib.sha256(full_cache.read_bytes()).hexdigest(),
        }
        del full_probabilities
        gc.collect()
    return {
        "status": "complete", "experiment": asdict(config), "seed": args.seed,
        "best_epoch": best_epoch, "selection_accuracy": best,
        "judgment_accuracy": judgment_accuracy, "model_sha256": digest,
        "out_dir": str(args.out_dir), "model_identity": model_identity,
        "ssl_adaptation_preflight_sha256": ssl_adaptation_preflight_sha256,
        "legacy_model_identity_absent": legacy_model_identity_absent,
        "loss_contract": loss_contract,
        "fixed_samples_8k": getattr(args, "fixed_samples_8k", None),
        **(full_valid_summary or {}),
        "elapsed_seconds": time.monotonic() - started,
    }


def add_common_arguments(parser: Any) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle_dir", type=Path)
    source.add_argument("--label_dir", type=Path)
    parser.add_argument("--audio_dir", type=Path)
    parser.add_argument("--split_manifest", type=Path, default=Path("outputs/split_manifest.json"))
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--chunk_seconds", type=float, default=4.0)
    parser.add_argument("--eval_calls", type=int, default=5_840)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ssl_adaptation_preflight", type=Path,
                        help="write-once binding for a local M1 SSL-adapted trunk")
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument(
        "--reevaluate_only", action="store_true",
        help="do not train; choose among existing epochN.pt on valid[:1200], then evaluate valid[1200:] once",
    )
    parser.add_argument(
        "--post_epoch_probe", action="store_true",
        help="no-fit real-data probe of checkpoint/selection/finalize on 2+2 calls; writes only _post_epoch_probe/",
    )
