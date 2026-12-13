"""M1 TitaNet full fine-tune runner (schema-12 candidate).

This runner is deliberately separate from the frozen TitaNet probe and from the
schema-11 late-fusion ZIP.  It trains only on the fixed Training split, keeps
caller spans inside their annotation boundaries, and writes an epoch
checkpoint before evaluating the internal development split.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.deployment_batch_contract import M1_DEPLOYMENT_BATCH_SIZE
from src.m1_ecapa_frozen_probe import (
    MAX_INPUT_SAMPLES_16K,
    MIN_INPUT_SAMPLES_16K,
    Call,
    caller_wave_16k,
    load_calls,
)


SCHEMA_VERSION = 12
MODEL_SOURCE = "nvidia/speakerverification_en_titanet_large"
SEED = 1001
DEFAULT_BATCH = 8
DEFAULT_ACCUMULATION = 1
DEFAULT_LR = 1e-5
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_EPOCHS = 3
TARGET_DIM = 192
SPLIT_MANIFEST_SHA256 = "4d22abc7ba651daf4a911c2bc93df3f4ba832dcc6f8f74835bee2374782044d0"
ALL_DATA_PROTOCOL_ID = "m1_titanet_full_training_all_20260918"
ALL_DATA_PROTOCOL_SHA256 = "1e97804173a0a35e469e1b3f074798bd5aa44fe6415b943ff0797238ec78bb50"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: dict[str, Any], *, overwrite: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def _runtime_versions() -> dict[str, str | None]:
    def version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "python": sys.version.split()[0],
        "torch": version("torch"),
        "nemo_toolkit": version("nemo_toolkit"),
        "transformers": version("transformers"),
    }


def _resolve_device(name: str) -> str:
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    return name


def _extract_embedding(output: Any, torch: Any) -> Any:
    tensors: list[Any] = []
    if torch.is_tensor(output):
        tensors = [output]
    elif isinstance(output, (tuple, list)):
        tensors = [item for item in output if torch.is_tensor(item)]
    candidates = [item for item in tensors if item.ndim >= 2 and item.shape[-1] == TARGET_DIM]
    if not candidates:
        raise RuntimeError("TitaNet forward did not expose a 192-dimensional embedding")
    embedding = candidates[-1]
    if embedding.ndim == 3 and embedding.shape[1] == 1:
        embedding = embedding[:, 0, :]
    if embedding.ndim != 2 or embedding.shape[1] != TARGET_DIM:
        raise RuntimeError(f"invalid TitaNet embedding shape: {tuple(embedding.shape)}")
    return embedding


def _forward_embedding(model: Any, waves: Sequence[np.ndarray], device: str) -> Any:
    import torch

    if not waves:
        raise ValueError("TitaNet batch is empty")
    maximum = max(max(int(wave.size), MIN_INPUT_SAMPLES_16K) for wave in waves)
    values = torch.zeros((len(waves), maximum), dtype=torch.float32, device=device)
    lengths = torch.empty((len(waves),), dtype=torch.long, device=device)
    for index, wave in enumerate(waves):
        if wave.ndim != 1 or wave.size < MIN_INPUT_SAMPLES_16K or not np.all(np.isfinite(wave)):
            raise ValueError("TitaNet received an invalid waveform")
        values[index, : wave.size] = torch.from_numpy(np.asarray(wave, dtype=np.float32)).to(device)
        lengths[index] = int(wave.size)
    output = model(input_signal=values, input_signal_length=lengths)
    embedding = _extract_embedding(output, torch)
    if not bool(torch.isfinite(embedding).all()):
        raise RuntimeError("TitaNet embedding is non-finite")
    return embedding


def _load_model(model_path: Path, device: str) -> Any:
    from nemo.collections.asr.models import EncDecSpeakerLabelModel

    if not model_path.is_file():
        raise FileNotFoundError(f"missing TitaNet checkpoint: {model_path}")
    model = EncDecSpeakerLabelModel.restore_from(str(model_path), map_location=device)
    model = model.to(device)
    # TitaNet's decoder.final is the pretrained closed-set speaker classifier
    # (its output dimension is the VoxCeleb training label count).  It is not
    # part of the binary gender task and must never be optimized.  The
    # embedding path in decoder._pooling/emb_layers remains trainable so the
    # 192-D representation can adapt to the caller-domain signal.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith("decoder.final."))
    frozen_classifier = [
        name for name, parameter in model.named_parameters()
        if name.startswith("decoder.final.") and not parameter.requires_grad
    ]
    if not frozen_classifier:
        raise RuntimeError("TitaNet pretrained speaker classifier was not frozen")
    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters or not any(parameter.requires_grad for parameter in parameters):
        raise RuntimeError("TitaNet full fine-tune has no trainable parameters")
    return model


def _trainable_parameters(model: Any) -> list[Any]:
    """Return only encoder/embedding parameters; never the speaker classifier."""
    parameters: list[Any] = []
    for name, parameter in model.named_parameters():
        if name.startswith("decoder.final."):
            if parameter.requires_grad:
                raise RuntimeError("pretrained speaker classifier entered the trainable set")
            continue
        if parameter.requires_grad:
            parameters.append(parameter)
    if not parameters:
        raise RuntimeError("TitaNet fine-tune has no encoder/embedding parameters")
    return parameters


def _freeze_batchnorm_statistics(model: Any) -> None:
    """Make batch=1 safe when a short waveform collapses the time axis to one."""
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def _batch_waves(calls: Sequence[Call], begin: int, batch_size: int) -> tuple[list[np.ndarray], np.ndarray]:
    batch = calls[begin : begin + batch_size]
    waves: list[np.ndarray] = []
    targets: list[int] = []
    for call in batch:
        wave, _ = caller_wave_16k(call)
        if wave.size > MAX_INPUT_SAMPLES_16K:
            wave = wave[:MAX_INPUT_SAMPLES_16K]
        waves.append(np.asarray(wave, dtype=np.float32))
        targets.append(int(call.target))
    return waves, np.asarray(targets, dtype=np.float32)


def _benchmark_model(model_path: Path, device: str, output: Path) -> dict[str, Any]:
    """Measure finite forward/backward and peak memory before training."""
    import torch

    lengths = (MIN_INPUT_SAMPLES_16K, 64_000, MAX_INPUT_SAMPLES_16K)
    results: list[dict[str, Any]] = []
    for batch_size in (DEFAULT_BATCH,):
        model = _load_model(model_path, device)
        trainable = _trainable_parameters(model)
        if batch_size == 1:
            _freeze_batchnorm_statistics(model)
        head = torch.nn.Linear(TARGET_DIM, 1, device=device)
        arm: dict[str, Any] = {"batch_size": batch_size, "passed": True, "cases": []}
        try:
            for length in lengths:
                waves = [np.zeros(length, dtype=np.float32) for _ in range(batch_size)]
                target = torch.zeros((batch_size, 1), dtype=torch.float32, device=device)
                model.zero_grad(set_to_none=True)
                head.zero_grad(set_to_none=True)
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                embedding = _forward_embedding(model, waves, device)
                logits = head(embedding)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
                loss.backward()
                finite = bool(torch.isfinite(loss)) and all(
                    parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                    for parameter in trainable + list(head.parameters())
                )
                peak = int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else 0
                arm["cases"].append({"samples": length, "finite": finite, "peak_memory_bytes": peak})
                if not finite:
                    arm["passed"] = False
        except (RuntimeError, MemoryError) as error:
            if "out of memory" in str(error).lower() or isinstance(error, MemoryError):
                arm["passed"] = False
                arm["error"] = f"{type(error).__name__}: {error}"
            else:
                raise
        finally:
            del trainable, head, model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        results.append(arm)
    if not results[0]["passed"]:
        raise RuntimeError(f"TitaNet batch {DEFAULT_BATCH} forward/backward benchmark failed: {results[0].get('error')}")
    selected = {"batch_size": DEFAULT_BATCH, "gradient_accumulation": DEFAULT_ACCUMULATION}
    report = {
        "schema_version": 1,
        "status": "complete",
        "metric_class": "training_resource_benchmark_not_a_score",
        "official_score": False,
        "device": device,
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "source_code_path": str(Path(__file__).resolve()),
        "source_code_sha256": sha256_file(Path(__file__).resolve()),
        "cases_samples": list(lengths),
        "arms": results,
        "selected": selected,
        "runtime": _runtime_versions(),
        "created_at_utc": utc_now(),
    }
    atomic_json(output, report, overwrite=False)
    return report


def _save_training_checkpoint(
    path: Path,
    model: Any,
    head: Any,
    optimizer: Any,
    *,
    epoch: int,
    args: argparse.Namespace,
    split_sha: str,
) -> None:
    import torch

    if path.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {path}")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "head_state_dict": head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "seed": SEED,
        "split_manifest_sha256": split_sha,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "runtime": _runtime_versions(),
        "execution_code_sha256": sha256_file(Path(__file__).resolve()),
        "fit_scope": getattr(args, "fit_scope", "split_train"),
        "fit_calls": int(getattr(args, "fit_calls", 23_360)),
        "protocol_id": getattr(args, "protocol_id", None),
        "protocol_sha256": getattr(args, "protocol_sha256", None),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _evaluate(
    model: Any,
    head: Any,
    calls: Sequence[Call],
    device: str,
    batch_size: int,
    output: Path,
    epoch: int,
    status: Path,
    started: float,
) -> dict[str, Any]:
    import torch

    model.eval(); head.eval()
    probabilities: list[float] = []
    targets: list[int] = []
    ids: list[str] = []
    with torch.inference_mode():
        for begin in range(0, len(calls), batch_size):
            waves, target = _batch_waves(calls, begin, batch_size)
            embedding = _forward_embedding(model, waves, device)
            probability = torch.sigmoid(head(embedding)).reshape(-1).cpu().numpy()
            probabilities.extend(float(value) for value in probability)
            targets.extend(int(value) for value in target)
            ids.extend(call.call_id for call in calls[begin : begin + len(waves)])
            atomic_json(status, {
                "schema_version": 1, "status": "running", "phase": "validate",
                "epoch": epoch, "completed": len(probabilities), "total": len(calls),
                "elapsed_seconds": time.monotonic() - started, "updated_at_utc": utc_now(),
                "pid": os.getpid(), "device": device, "batch_size": batch_size,
            })
    probabilities_array = np.asarray(probabilities, dtype=np.float64)
    target_array = np.asarray(targets, dtype=np.uint8)
    predicted = probabilities_array >= 0.5
    correct = int(np.count_nonzero(predicted == target_array))
    if output.exists():
        raise FileExistsError(f"refusing to overwrite validation cache: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez(handle, ids=np.asarray(ids), target=target_array, probability=probabilities_array)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "epoch": epoch, "calls": len(calls), "correct": correct,
        "accuracy": correct / max(len(calls), 1), "probabilities": str(output),
        "probabilities_sha256": sha256_file(output),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size < 1 or args.gradient_accumulation < 1:
        raise ValueError("batch size and gradient accumulation must be positive")
    if args.device != "cuda":
        raise ValueError("TitaNet full fine-tune requires --device cuda")
    if args.fit_scope not in {"split_train", "all_training"}:
        raise ValueError("fit_scope must be split_train or all_training")
    protocol_sha = None
    if args.fit_scope == "all_training":
        if args.protocol is None or not args.protocol.is_file():
            raise FileNotFoundError("--protocol is required for all_training")
        protocol_sidecar = args.protocol.with_suffix(".sha256")
        protocol_sha = sha256_file(args.protocol)
        if protocol_sha != ALL_DATA_PROTOCOL_SHA256:
            raise ValueError("TitaNet all-training protocol SHA mismatch")
        if not protocol_sidecar.is_file() or protocol_sidecar.read_text(encoding="utf-8").split() != [protocol_sha, args.protocol.name]:
            raise ValueError("TitaNet all-training protocol sidecar mismatch")
        protocol_payload = json.loads(args.protocol.read_text(encoding="utf-8"))
        if protocol_payload.get("candidate_id") != ALL_DATA_PROTOCOL_ID:
            raise ValueError("TitaNet all-training protocol candidate mismatch")
        data_contract = protocol_payload.get("data_contract", {})
        input_contract = protocol_payload.get("input_contract", {})
        optimization = protocol_payload.get("optimization", {})
        if data_contract.get("fit_scope") != "all_training" or data_contract.get("fit_calls") != 29_200:
            raise ValueError("TitaNet all-training protocol fit count mismatch")
        if data_contract.get("split_manifest_sha256") != SPLIT_MANIFEST_SHA256:
            raise ValueError("TitaNet all-training protocol split mismatch")
        if data_contract.get("organizer_validation_used_for_fit") is not False:
            raise ValueError("organizer Validation must not be used for TitaNet fit")
        if (
            input_contract.get("batch_size") != DEFAULT_BATCH
            or input_contract.get("gradient_accumulation") != DEFAULT_ACCUMULATION
            or optimization.get("seed") != SEED
            or optimization.get("epochs") != 3
            or float(optimization.get("learning_rate", -1.0)) != DEFAULT_LR
            or float(optimization.get("weight_decay", -1.0)) != DEFAULT_WEIGHT_DECAY
            or args.batch_size != DEFAULT_BATCH
            or args.gradient_accumulation != DEFAULT_ACCUMULATION
            or args.epochs != 3
            or float(args.lr) != DEFAULT_LR
            or float(args.weight_decay) != DEFAULT_WEIGHT_DECAY
        ):
            raise ValueError("CLI values differ from the sealed TitaNet all-training protocol")
        args.protocol_id = ALL_DATA_PROTOCOL_ID
        args.protocol_sha256 = protocol_sha
    else:
        if args.protocol is not None:
            raise ValueError("--protocol is only valid with --fit_scope all_training")
        args.protocol_id = None
        args.protocol_sha256 = None
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"TitaNet full fine-tune output is not empty: {args.output_dir}")
    for path, label in (
        (args.label_dir, "label directory"),
        (args.audio_dir, "audio directory"),
        (args.split_manifest, "split manifest"),
        (args.model_path, "TitaNet model"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"missing {label}: {path}")
    _seed_everything(SEED)
    device = _resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, split_sha = None, None
    calls, split_sha = load_calls(args.label_dir, args.audio_dir, args.split_manifest)
    if split_sha != SPLIT_MANIFEST_SHA256:
        raise ValueError("unexpected fixed split manifest SHA")
    train_calls = [call for call in calls if call.split == "train"]
    valid_calls = [call for call in calls if call.split == "valid"]
    if len(train_calls) != 23_360 or len(valid_calls) != 5_840:
        raise ValueError("fixed Training split counts differ")
    if args.fit_scope == "all_training":
        fit_calls = sorted(calls, key=lambda call: call.call_id)
        valid_calls = []
        if len(fit_calls) != 29_200 or len({call.call_id for call in fit_calls}) != 29_200:
            raise ValueError("fixed all-training call count or uniqueness differs")
    else:
        fit_calls = sorted(train_calls, key=lambda call: call.call_id)
    args.fit_calls = len(fit_calls)
    model_path = args.model_path
    benchmark_path = args.output_dir / "benchmark.json"
    benchmark = _benchmark_model(model_path, device, benchmark_path)
    if args.benchmark_only:
        atomic_json(args.output_dir / "status.terminal.json", {
            "schema_version": 1,
            "status": "complete",
            "phase": "benchmark_only",
            "updated_at_utc": utc_now(),
            "pid": os.getpid(),
            "device": device,
            "benchmark": str(benchmark_path),
            "benchmark_sha256": sha256_file(benchmark_path),
        }, overwrite=False)
        return benchmark
    selected = benchmark["selected"]
    if args.batch_size != int(selected["batch_size"]) or args.gradient_accumulation != int(selected["gradient_accumulation"]):
        raise ValueError(
            "batch/accumulation do not match the pre-training benchmark selection: "
            f"expected {selected}, got batch={args.batch_size}, accumulation={args.gradient_accumulation}"
        )
    model = _load_model(model_path, device)
    import torch

    head = torch.nn.Linear(TARGET_DIM, 1, device=device)
    trainable_parameters = _trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        trainable_parameters + list(head.parameters()), lr=args.lr, weight_decay=args.weight_decay
    )
    status = args.output_dir / "status.live.json"
    started = time.monotonic()
    log_path = args.output_dir / "run.log"
    with log_path.open("x", encoding="utf-8") as log:
        log.write(f"start pid={os.getpid()} device={device} batch={args.batch_size} accumulation={args.gradient_accumulation}\n")
        log.flush()
    epoch_reports: list[dict[str, Any]] = []
    for epoch in range(args.epochs):
        model.train(); head.train()
        if args.batch_size == 1:
            _freeze_batchnorm_statistics(model)
        optimizer.zero_grad(set_to_none=True)
        applied_steps = 0
        attempted_steps = 0
        running_loss = 0.0
        for begin in range(0, len(fit_calls), args.batch_size):
            waves, target = _batch_waves(fit_calls, begin, args.batch_size)
            target_tensor = torch.from_numpy(target).to(device).reshape(-1, 1)
            embedding = _forward_embedding(model, waves, device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(embedding), target_tensor)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite TitaNet loss at epoch={epoch} step={attempted_steps}")
            group_size = min(args.gradient_accumulation, max(1, (len(fit_calls) - begin + args.batch_size - 1) // args.batch_size))
            (loss / float(group_size)).backward()
            running_loss += float(loss.detach().cpu())
            attempted_steps += 1
            is_last = begin + args.batch_size >= len(fit_calls)
            if attempted_steps % args.gradient_accumulation == 0 or is_last:
                finite_grad = all(
                    parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                    for parameter in trainable_parameters + list(head.parameters())
                )
                if not finite_grad:
                    raise RuntimeError(f"non-finite TitaNet gradient at epoch={epoch} step={attempted_steps}")
                torch.nn.utils.clip_grad_norm_(trainable_parameters + list(head.parameters()), 5.0)
                optimizer.step(); optimizer.zero_grad(set_to_none=True); applied_steps += 1
            if attempted_steps == 1 or attempted_steps % 100 == 0 or is_last:
                atomic_json(status, {
                    "schema_version": 1, "status": "running", "phase": "train",
                    "epoch": epoch, "step": attempted_steps, "total": (len(fit_calls) + args.batch_size - 1) // args.batch_size,
                    "applied_steps": applied_steps, "elapsed_seconds": time.monotonic() - started,
                    "updated_at_utc": utc_now(), "pid": os.getpid(), "device": device,
                    "batch_size": args.batch_size, "gradient_accumulation": args.gradient_accumulation,
                })
        checkpoint = args.output_dir / f"epoch{epoch}.pt"
        _save_training_checkpoint(checkpoint, model, head, optimizer, epoch=epoch, args=args, split_sha=split_sha)
        if valid_calls:
            valid_report = _evaluate(
                model, head, valid_calls, device, args.batch_size,
                args.output_dir / f"validation_epoch{epoch}.npz", epoch, status, started,
            )
        else:
            valid_report = {
                "epoch": epoch, "calls": 0, "correct": None, "accuracy": None,
                "metric_class": "development_not_scored_all_fit",
                "probabilities": None, "probabilities_sha256": None,
            }
        valid_report.update({
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
            "train_attempted_steps": attempted_steps, "train_applied_steps": applied_steps,
            "train_mean_loss": running_loss / max(attempted_steps, 1),
        })
        epoch_reports.append(valid_report)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(valid_report, ensure_ascii=False) + "\n"); log.flush()
    best = (epoch_reports[-1] if not valid_calls else max(epoch_reports, key=lambda item: (item["correct"], -item["epoch"])))
    best_checkpoint = Path(best["checkpoint"])
    best_payload = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(best_payload["model_state_dict"], strict=True)
    head.load_state_dict(best_payload["head_state_dict"], strict=True)
    best_dir = args.output_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    nemo_path = best_dir / "titanet_finetuned.nemo"
    if nemo_path.exists():
        raise FileExistsError(f"refusing to overwrite fine-tuned NeMo model: {nemo_path}")
    model.save_to(str(nemo_path))
    head_path = best_dir / "linear_head.npz"
    if head_path.exists():
        raise FileExistsError(f"refusing to overwrite fine-tuned head: {head_path}")
    with head_path.open("xb") as handle:
        np.savez(
            handle,
            scaler_mean=np.zeros(TARGET_DIM, dtype=np.float64),
            scaler_population_std=np.ones(TARGET_DIM, dtype=np.float64),
            coef=head.weight.detach().cpu().numpy().astype(np.float64),
            intercept=head.bias.detach().cpu().numpy().astype(np.float64),
        )
    result = {
        "schema_version": SCHEMA_VERSION, "status": "complete",
        "metric_class": "development_candidate_not_official_score", "official_score": False,
        "candidate_id": (ALL_DATA_PROTOCOL_ID if args.fit_scope == "all_training" else "m1_titanet_full_finetune_seed1001"),
        "model_source": MODEL_SOURCE, "model_source_sha256": sha256_file(model_path),
        "split_manifest_sha256": split_sha, "seed": SEED,
        "fit_scope": args.fit_scope, "fit_calls": len(fit_calls),
        "device": device, "batch_size": args.batch_size,
        "deployment_batch_size": M1_DEPLOYMENT_BATCH_SIZE,
        "gradient_accumulation": args.gradient_accumulation, "epochs": args.epochs,
        "learning_rate": args.lr, "weight_decay": args.weight_decay,
        "benchmark": str(benchmark_path), "benchmark_sha256": sha256_file(benchmark_path),
        "execution_code_path": str(Path(__file__).resolve()),
        "execution_code_sha256": sha256_file(Path(__file__).resolve()),
        "epoch_reports": epoch_reports, "best_epoch": best["epoch"],
        "best_internal_valid_accuracy": best["accuracy"],
        "best_model_path": str(nemo_path),
        "best_model_sha256": sha256_file(nemo_path),
        "best_head_path": str(head_path),
        "best_head_sha256": sha256_file(head_path),
        "trainable_parameter_count": int(sum(parameter.numel() for parameter in trainable_parameters)),
        "frozen_speaker_classifier_prefix": "decoder.final",
        "batch1_batchnorm_statistics_frozen": bool(args.batch_size == 1),
        "runtime": _runtime_versions(), "completed_at_utc": utc_now(),
        "protocol_id": args.protocol_id, "protocol_sha256": args.protocol_sha256,
    }
    atomic_json(args.output_dir / "run_manifest.json", result, overwrite=False)
    atomic_json(status, {
        "schema_version": 1, "status": "complete", "phase": "write_outputs",
        "step": len(epoch_reports), "total": args.epochs,
        "elapsed_seconds": time.monotonic() - started, "updated_at_utc": utc_now(),
        "pid": os.getpid(), "device": device, "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "run_manifest_sha256": sha256_file(args.output_dir / "run_manifest.json"),
    })
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--label_dir", type=Path, required=True)
    parser.add_argument("--audio_dir", type=Path, required=True)
    parser.add_argument("--split_manifest", type=Path, required=True)
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--fit_scope", choices=("split_train", "all_training"), default="split_train")
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--gradient_accumulation", type=int, default=DEFAULT_ACCUMULATION)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument(
        "--benchmark_only", action="store_true",
        help="Run only the pre-training representative forward/backward benchmark; never fit weights.",
    )
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2))
    except BaseException:
        if args.output_dir.exists():
            atomic_json(args.output_dir / "status.terminal.json", {
                "schema_version": 1, "status": "failed", "phase": "exception",
                "updated_at_utc": utc_now(), "pid": os.getpid(),
                "traceback": traceback.format_exc(),
            })
        raise


if __name__ == "__main__":
    main()
