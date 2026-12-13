"""Mission 1 full-Training all-unfrozen WavLM-SV candidate.

This runner deliberately has no validation loop: all 29,200 calls in the fixed
Training manifest (the old train and internal-valid portions) are fit data.  The
organizer Validation directory is never read here.  It emits epoch checkpoints
and a write-once training report; deployment scoring is a separate step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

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
    pitch_augment,
    resolve_pitch_backend,
)
from src.ssl_utils import MIN_XVECTOR_SAMPLES, prepare_ssl_batch

PROTOCOL_ID = "m1_full_training_all_unfrozen_3epoch_20260918"
PROTOCOL_SHA = "ae5ef6a72fd07b60665ee8884ea2bef3ac470c4e98bfd1a27e70af5469dd5332"
SPLIT_SHA = "4d22abc7ba651daf4a911c2bc93df3f4ba832dcc6f8f74835bee2374782044d0"
M1_BATCH = 16
M1_ACCUM = 1
EXPECTED_CALLS = 29_200


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_once_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"write-once output exists: {path}")
    _atomic_json(path, payload)


def _checkpoint(path: Path, model: Gender, config: ExperimentConfig, args: argparse.Namespace, epoch: int) -> str:
    if path.exists():
        raise FileExistsError(f"write-once checkpoint exists: {path}")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": {
            **{k: v for k, v in vars(config).items()},
            "freeze_feature_encoder": False,
            "chunk_seconds": 4.0,
            "chunk_aggregation": "mean_logit",
            "head_type": "Gender",
            "model_kind": "wavlm_sv_finetuned_candidate_linear",
            "normalization_mode": "batch_max",
            "separator_samples": 0,
        },
        "seed": args.seed,
        "epoch": epoch,
        "model_identity": {"kind": "model_id", "model_name": MODEL},
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": PROTOCOL_SHA,
        "split_manifest_sha256": SPLIT_SHA,
        "fit_calls": EXPECTED_CALLS,
        "organizer_validation_used_for_fit": False,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return _sha(path)


def run(args: argparse.Namespace) -> dict:
    split = Path(args.split_manifest)
    protocol = Path(args.protocol)
    # Match the repository-wide protocol sidecar convention used by builders:
    # ``foo.json`` -> ``foo.sha256``.
    protocol_sidecar = protocol.with_suffix(".sha256")
    if not protocol.is_file() or not protocol_sidecar.is_file() or _sha(protocol) != PROTOCOL_SHA:
        raise ValueError("full-data M1 protocol or its sealed SHA is missing/different")
    if protocol_sidecar.read_text(encoding="utf-8").split() != [PROTOCOL_SHA, protocol.name]:
        raise ValueError("full-data M1 protocol sidecar mismatch")
    if json.loads(protocol.read_text(encoding="utf-8")).get("candidate_id") != PROTOCOL_ID:
        raise ValueError("full-data M1 protocol candidate identity mismatch")
    if _sha(split) != SPLIT_SHA:
        raise ValueError("split manifest SHA is not the fixed mission manifest")
    if (args.model_name != MODEL or args.batch != M1_BATCH or args.accum != M1_ACCUM or
            args.epochs != 3 or args.seed != 1001 or args.chunk_seconds != 4.0 or
            args.lr_ssl != 1e-5 or args.lr_conv != 1e-6 or args.lr_head != 1e-3):
        raise ValueError("CLI values differ from the sealed full-data M1 protocol")
    if args.smoke_steps < 0:
        raise ValueError("smoke_steps must be non-negative")
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    records, waveform = load_records(args)
    if len(records) != EXPECTED_CALLS or {r.split for r in records} != {"train", "valid"}:
        raise ValueError("fixed Training manifest must provide 23,360 train + 5,840 internal-valid calls")
    fit = sorted(records, key=lambda r: r.call)
    if len({r.call for r in fit}) != EXPECTED_CALLS:
        raise ValueError("duplicate Training call IDs")
    device = _device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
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
    status = out / "live_status.json"
    _atomic_json(status, {"schema_version": 1, "status": "running", "phase": "preflight",
                          "step": 0, "completed": 0, "total": total_steps,
                          "elapsed_seconds": 0.0, "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          "pid": os.getpid(), "device": device, "fit_calls": len(fit)})
    started = time.monotonic(); step = 0
    for epoch in range(args.epochs):
        model.train(); order = rng.permutation(len(fit)); pending = 0
        optimizer.zero_grad(set_to_none=True)
        for begin in range(0, len(order), args.batch):
            waves, targets = [], []
            for index in order[begin:begin + args.batch]:
                record = fit[int(index)]; values = waveform(record)
                if len(values) < 800:
                    raise RuntimeError(f"caller waveform below floor: {record.call}")
                start = 0 if len(values) <= chunk else int(rng.integers(0, len(values) - chunk + 1))
                waves.append(values[start:start + chunk]); targets.append(float(record.target))
            inputs, mask = prepare_ssl_batch(waves, extractor, device, minimum_samples=MIN_XVECTOR_SAMPLES)
            target = torch.tensor(targets, dtype=torch.float32, device=device)
            logits = model(inputs, mask)
            loss = F.binary_cross_entropy_with_logits(logits, target) / args.accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch={epoch} step={step + 1}")
            loss.backward(); pending += 1; step += 1
            if pending == args.accum or begin + args.batch >= len(order):
                if pending != args.accum:
                    scale = args.accum / pending
                    for parameter in model.parameters():
                        if parameter.grad is not None: parameter.grad.mul_(scale)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"non-finite gradient at epoch={epoch} step={step}")
                optimizer.step(); optimizer.zero_grad(set_to_none=True); pending = 0
            if args.smoke_steps and step >= args.smoke_steps:
                _atomic_json(status, {"schema_version": 1, "status": "smoke_complete", "phase": "smoke",
                    "step": step, "completed": step, "total": total_steps,
                    "elapsed_seconds": time.monotonic() - started,
                    "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "pid": os.getpid(), "device": device})
                return {"status": "smoke_complete", "steps": step, "device": device,
                        "fit_calls": EXPECTED_CALLS, "protocol_sha256": PROTOCOL_SHA}
            if step == 1 or step % args.heartbeat_steps == 0:
                _atomic_json(status, {"schema_version": 1, "status": "running", "phase": "training",
                    "step": step, "completed": step, "total": total_steps,
                    "elapsed_seconds": time.monotonic() - started,
                    "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "pid": os.getpid(), "device": device, "epoch": epoch, "loss": float(loss.detach()) * args.accum})
        sha = _checkpoint(out / f"epoch{epoch}.pt", model, config, args, epoch)
        print(json.dumps({"phase": "checkpoint", "epoch": epoch, "checkpoint_sha256": sha}), flush=True)
    final = out / f"epoch{args.epochs - 1}.pt"
    best = out / "best.pt"
    if best.exists(): raise FileExistsError(f"write-once best checkpoint exists: {best}")
    best.write_bytes(final.read_bytes())
    best_sha = _sha(best)
    report = {"schema_version": 1, "candidate_id": PROTOCOL_ID,
              "status": "complete", "metric_class": "development_only_training_artifact",
              "fit_calls": EXPECTED_CALLS, "organizer_validation_used_for_fit": False,
              "selected_epoch": args.epochs - 1, "model_sha256": best_sha,
              "result": {"model_sha256": best_sha, "experiment": vars(config)},
              "device": device, "elapsed_seconds": time.monotonic() - started,
              "split_manifest_sha256": SPLIT_SHA, "protocol_sha256": PROTOCOL_SHA}
    _write_once_json(out / "training_report.json", report)
    _atomic_json(status, {"schema_version": 1, "status": "complete", "phase": "complete",
                          "step": step, "completed": step, "total": total_steps,
                          "elapsed_seconds": time.monotonic() - started,
                          "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          "pid": os.getpid(), "device": device, "checkpoint_sha256": best_sha})
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label_dir", type=Path, required=True); parser.add_argument("--audio_dir", type=Path, required=True)
    parser.add_argument("--bundle_dir", type=Path, default=None)
    parser.add_argument("--split_manifest", type=Path, required=True); parser.add_argument("--protocol", type=Path, required=True); parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--model_name", default=MODEL); parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=M1_BATCH); parser.add_argument("--accum", type=int, default=M1_ACCUM)
    parser.add_argument("--epochs", type=int, default=3); parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--lr_ssl", type=float, default=1e-5); parser.add_argument("--lr_conv", type=float, default=1e-6)
    parser.add_argument("--lr_head", type=float, default=1e-3); parser.add_argument("--chunk_seconds", type=float, default=4.0)
    parser.add_argument("--heartbeat_steps", type=int, default=50)
    parser.add_argument("--smoke_steps", type=int, default=0, help="diagnostic steps; emits no checkpoint or score")
    args = parser.parse_args(); print(json.dumps(run(args), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()
