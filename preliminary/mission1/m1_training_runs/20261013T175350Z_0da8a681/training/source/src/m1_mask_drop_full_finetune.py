"""M1 all-Training WavLM full fine-tune with fixed 660 Hz mask removal.

This is a candidate-only runner.  It fits the fixed 29,200-call Training
population, never reads organizer Validation, and emits epoch checkpoints
before any later packaging/scoring step.  The mask-drop transform is applied
to both training and deployment candidates through the same utility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoFeatureExtractor

from src.finetune_m1 import Gender, MODEL, SAMPLE_RATE
from src.m1_experiment_common import (
    ExperimentConfig,
    _device,
    _optimizer,
    load_records,
)
from src.m1_mask_drop_660hz import mask_drop_waveform
from src.ssl_utils import MIN_XVECTOR_SAMPLES, prepare_ssl_batch


PROTOCOL_ID = "m1_mask_drop_660hz_full_finetune_20260919"
SPLIT_SHA256 = "4d22abc7ba651daf4a911c2bc93df3f4ba832dcc6f8f74835bee2374782044d0"
EXPECTED_CALLS = 29_200
M1_BATCH = 8  # deployment chunk-inference batch contract
TRAIN_BATCH = 16
M1_ACCUM = 1
EPOCHS = 3
SEED = 1001
CHUNK_SECONDS = 4.0
LR_SSL = 1e-5
LR_CONV = 1e-6
LR_HEAD = 1e-3


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(partial, path)


def _resource(device: str) -> dict[str, Any]:
    result: dict[str, Any] = {"cpu_count": os.cpu_count()}
    if hasattr(os, "getloadavg"):
        result["load_average"] = list(os.getloadavg())
    if device == "cuda" and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        result.update({"cuda_free_bytes": int(free), "cuda_total_bytes": int(total)})
    return result


def _sealed_code_check(root: Path, protocol_payload: dict[str, Any]) -> None:
    files = protocol_payload.get("execution_code_sha256")
    if not isinstance(files, dict) or not files:
        raise ValueError("protocol execution_code_sha256 is missing")
    for relative, expected in files.items():
        path = root / relative
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"execution code SHA mismatch: {relative}")


def _load_protocol(root: Path, path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    sidecar = path.with_suffix(".sha256")
    if not sidecar.is_file():
        raise FileNotFoundError(sidecar)
    fields = sidecar.read_text(encoding="utf-8").split()
    if fields != [_sha(path), path.name]:
        raise ValueError("protocol sidecar does not bind protocol bytes")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("candidate_id") != PROTOCOL_ID:
        raise ValueError("protocol candidate_id mismatch")
    if payload.get("split_manifest_sha256") != SPLIT_SHA256:
        raise ValueError("protocol split manifest mismatch")
    _sealed_code_check(root, payload)
    return payload


def _verify_protocol_contract(payload: dict[str, Any]) -> None:
    model = payload.get("model", {})
    deployment = payload.get("deployment_contract", {})
    preprocessing = payload.get("preprocessing", {})
    expected_model = {
        "backbone": MODEL, "freeze_feature_encoder": False, "seed": SEED,
        "epochs": EPOCHS, "lr_ssl": LR_SSL, "lr_conv": LR_CONV, "lr_head": LR_HEAD,
        "gradient_checkpointing": False,
    }
    for key, expected in expected_model.items():
        if model.get(key) != expected:
            raise ValueError(f"protocol model contract mismatch: {key}")
    expected_deployment = {
        "batch_size": M1_BATCH, "chunk_seconds": CHUNK_SECONDS,
        "chunk_aggregation": "mean_logit", "threshold": 0.5,
    }
    for key, expected in expected_deployment.items():
        if deployment.get(key) != expected:
            raise ValueError(f"protocol deployment contract mismatch: {key}")
    expected_preprocessing = {
        "name": "fixed_660hz_mask_drop_before_4s_chunk",
        "apply_before_random_crop": True, "apply_to_training_and_deployment": True,
        "minimum_xvector_samples": MIN_XVECTOR_SAMPLES,
        "min_consecutive_frames": 5, "frame_samples": 512, "hop_samples": 80,
        "nfft": 1024, "snr_db_min": 15.0, "power_fraction_min": 0.2,
    }
    for key, expected in expected_preprocessing.items():
        if preprocessing.get(key) != expected:
            raise ValueError(f"protocol preprocessing contract mismatch: {key}")


def _preflight_transform() -> None:
    """Exercise the detector/compaction boundary before loading the model."""
    from src.m1_mask_drop_660hz import TONE_FRAME_SAMPLES, TONE_HOP_SAMPLES
    timeline = np.arange(16_000, dtype=np.float32) / SAMPLE_RATE
    synthetic = np.zeros_like(timeline)
    tone = np.sin(2.0 * np.pi * 660.0 * timeline).astype(np.float32)
    begin = 4 * TONE_HOP_SAMPLES
    end = begin + 8 * TONE_HOP_SAMPLES + TONE_FRAME_SAMPLES
    synthetic[begin:end] = tone[begin:end]
    cleaned = mask_drop_waveform(synthetic)
    if not np.all(np.isfinite(cleaned)) or len(cleaned) >= len(synthetic):
        raise ValueError("synthetic mask-drop preflight did not remove the fixed tone")
    off_band = np.sin(2.0 * np.pi * 900.0 * timeline).astype(np.float32)
    if not np.array_equal(mask_drop_waveform(off_band), off_band):
        raise ValueError("synthetic off-band preflight changed a non-target tone")


def _save_checkpoint(path: Path, model: Gender, config: ExperimentConfig, args: argparse.Namespace, epoch: int) -> str:
    if path.exists():
        raise FileExistsError(f"checkpoint is write-once: {path}")
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    payload = {
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "config": {**vars(config), "freeze_feature_encoder": False, "chunk_seconds": CHUNK_SECONDS,
                   "chunk_aggregation": "mean_logit", "head_type": "Gender",
                   "preprocessing": "fixed_660hz_mask_drop_before_4s_chunk", "batch_size": TRAIN_BATCH,
                   "gradient_accumulation": M1_ACCUM},
        "seed": args.seed, "epoch": epoch, "model_identity": {"kind": "model_id", "model_name": MODEL},
        "protocol_id": PROTOCOL_ID, "split_manifest_sha256": SPLIT_SHA256,
        "fit_calls": EXPECTED_CALLS, "organizer_validation_used_for_fit": False,
    }
    torch.save(payload, partial)
    os.replace(partial, path)
    return _sha(path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.repo_root).resolve()
    protocol_path = Path(args.protocol).resolve()
    protocol = _load_protocol(root, protocol_path)
    _verify_protocol_contract(protocol)
    split = Path(args.split_manifest).resolve()
    if _sha(split) != SPLIT_SHA256:
        raise ValueError("split manifest is not the fixed mission manifest")
    input_paths = [item for item in (args.label_dir, args.audio_dir, args.bundle_dir, args.out_dir) if item is not None]
    if any("validation" in str(Path(item).resolve()).lower() for item in input_paths):
        raise ValueError("mask-drop training refuses organizer Validation paths")
    if (args.model_name != MODEL or args.batch != TRAIN_BATCH or args.accum != M1_ACCUM
            or args.epochs != EPOCHS or args.seed != SEED or args.chunk_seconds != CHUNK_SECONDS
            or args.lr_ssl != LR_SSL or args.lr_conv != LR_CONV or args.lr_head != LR_HEAD):
        raise ValueError("CLI values differ from the sealed mask-drop protocol")
    if args.smoke_steps < 0 or args.heartbeat_steps < 1:
        raise ValueError("invalid smoke/heartbeat settings")
    out = Path(args.out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    records, original_waveform = load_records(args)
    if len(records) != EXPECTED_CALLS or {record.split for record in records} != {"train", "valid"}:
        raise ValueError("fixed Training manifest must provide 23,360 train + 5,840 internal-valid calls")
    fit = sorted(records, key=lambda record: record.call)
    if len({record.call for record in fit}) != EXPECTED_CALLS:
        raise ValueError("duplicate Training call IDs")
    # The transform is intentionally target-free and is applied once at the
    # waveform boundary, before random 4-second crop selection.
    def waveform(record: Any) -> np.ndarray:
        cleaned = mask_drop_waveform(original_waveform(record))
        if cleaned.size < MIN_XVECTOR_SAMPLES:
            raise RuntimeError(f"mask-drop waveform below floor: {record.call}")
        return cleaned

    _preflight_transform()
    device = _device(args.device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = Gender(freeze_feature_encoder=False, model_name=args.model_name).to(device)
    extractor = AutoFeatureExtractor.from_pretrained(args.model_name, local_files_only=True)
    config = ExperimentConfig(
        experiment_id=PROTOCOL_ID, epochs=args.epochs, lr_ssl=args.lr_ssl,
        lr_head=args.lr_head, freeze_feature_encoder=False, lr_conv=args.lr_conv,
    )
    optimizer = _optimizer(model, config)
    rng = np.random.default_rng(args.seed)
    chunk = int(round(args.chunk_seconds * SAMPLE_RATE))
    total_steps = math.ceil(len(fit) / args.batch) * args.epochs
    status_path = out / "live_status.json"
    started = time.monotonic()

    def update(status: str, phase: str, step: int, epoch: int | None, loss: float | None = None) -> None:
        payload: dict[str, Any] = {"schema_version": 1, "status": status, "phase": phase,
            "step": step, "completed": step, "total": total_steps,
            "elapsed_seconds": time.monotonic() - started,
            "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pid": os.getpid(), "device": device, "epoch": epoch,
            "resource": _resource(device), "fit_calls": EXPECTED_CALLS}
        if loss is not None: payload["loss"] = loss
        _atomic_json(status_path, payload)

    update("running", "preflight", 0, 0)
    step = 0
    for epoch in range(args.epochs):
        model.train(); order = rng.permutation(len(fit)); pending = 0
        optimizer.zero_grad(set_to_none=True)
        for begin in range(0, len(order), args.batch):
            waves: list[np.ndarray] = []; targets: list[float] = []
            for index in order[begin : begin + args.batch]:
                values = waveform(fit[int(index)])
                start = 0 if len(values) <= chunk else int(rng.integers(0, len(values) - chunk + 1))
                waves.append(values[start : start + chunk]); targets.append(float(fit[int(index)].target))
            inputs, attention = prepare_ssl_batch(waves, extractor, device, minimum_samples=MIN_XVECTOR_SAMPLES)
            target = torch.tensor(targets, dtype=torch.float32, device=device)
            logits = model(inputs, attention)
            loss = F.binary_cross_entropy_with_logits(logits, target) / args.accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch={epoch} step={step + 1}")
            loss.backward(); pending += 1; step += 1
            if pending == args.accum or begin + args.batch >= len(order):
                if pending != args.accum:
                    correction = args.accum / pending
                    for parameter in model.parameters():
                        if parameter.grad is not None: parameter.grad.mul_(correction)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"non-finite gradient at epoch={epoch} step={step}")
                optimizer.step(); optimizer.zero_grad(set_to_none=True); pending = 0
            if args.smoke_steps and step >= args.smoke_steps:
                update("smoke_complete", "smoke", step, epoch, float(loss.detach()) * args.accum)
                return {"status": "smoke_complete", "steps": step, "protocol_id": PROTOCOL_ID}
            if step == 1 or step % args.heartbeat_steps == 0:
                update("running", "training", step, epoch, float(loss.detach()) * args.accum)
        checkpoint = out / f"epoch{epoch}.pt"
        checkpoint_sha = _save_checkpoint(checkpoint, model, config, args, epoch)
        print(json.dumps({"phase": "checkpoint", "epoch": epoch, "checkpoint_sha256": checkpoint_sha}), flush=True)
        update("running", "checkpoint_saved", step, epoch)
    best = out / "best.pt"
    if best.exists():
        raise FileExistsError(f"best checkpoint is write-once: {best}")
    partial_best = best.with_name(f".{best.name}.{os.getpid()}.partial")
    shutil.copyfile(out / f"epoch{args.epochs - 1}.pt", partial_best)
    os.replace(partial_best, best)
    best_sha = _sha(best)
    report = {"schema_version": 1, "candidate_id": PROTOCOL_ID, "status": "complete",
        "metric_class": "development_only_training_artifact", "official_score": False,
        "fit_calls": EXPECTED_CALLS, "organizer_validation_used_for_fit": False,
        "selected_epoch": args.epochs - 1, "model_sha256": best_sha, "device": device,
        "elapsed_seconds": time.monotonic() - started, "split_manifest_sha256": SPLIT_SHA256,
        "protocol_sha256": _sha(protocol_path), "preprocessing": "fixed_660hz_mask_drop_before_4s_chunk",
        "result": {"model_sha256": best_sha, "experiment": vars(config)}}
    _atomic_json(out / "training_report.json", report)
    update("complete", "complete", step, args.epochs - 1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", type=Path, default=Path("."))
    parser.add_argument("--label_dir", type=Path, default=None); parser.add_argument("--audio_dir", type=Path, default=None)
    parser.add_argument("--bundle_dir", type=Path, default=None)
    parser.add_argument("--split_manifest", type=Path, required=True); parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True); parser.add_argument("--model_name", default=MODEL)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=TRAIN_BATCH); parser.add_argument("--accum", type=int, default=M1_ACCUM)
    parser.add_argument("--epochs", type=int, default=EPOCHS); parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lr_ssl", type=float, default=LR_SSL); parser.add_argument("--lr_conv", type=float, default=LR_CONV)
    parser.add_argument("--lr_head", type=float, default=LR_HEAD); parser.add_argument("--chunk_seconds", type=float, default=CHUNK_SECONDS)
    parser.add_argument("--heartbeat_steps", type=int, default=50)
    parser.add_argument("--smoke_steps", type=int, default=0)
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
