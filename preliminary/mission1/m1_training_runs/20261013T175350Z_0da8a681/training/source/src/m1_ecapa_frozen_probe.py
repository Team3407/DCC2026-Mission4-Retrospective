"""M1 ECAPA frozen-embedding + linear-head development probe.

The probe is deliberately separate from the WavLM submission path.  It reads
Training WAV/JSON only, keeps caller (``speaker == 1``) spans, and never opens
organizer Validation.  The ECAPA encoder is frozen; only a train-split scaler
and logistic head are fit.  Outputs are development diagnostics and are never
official scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.signal import resample_poly

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio import decode_wav
from src.common import TRAIN_AUDIO_DIR, TRAIN_LABEL_DIR
from src.deployment_batch_contract import M1_DEPLOYMENT_BATCH_SIZE
from src.loaders import load_m1_feature_segments, load_m1_training_target, preprocess_m1


SPLIT_MANIFEST_SHA256 = (
    "4d22abc7ba651daf4a911c2bc93df3f4ba832dcc6f8f74835bee2374782044d0"
)
TRAIN_CALLS = 23_360
INTERNAL_VALID_CALLS = 5_840
TOTAL_TRAINING_CALLS = TRAIN_CALLS + INTERNAL_VALID_CALLS
INPUT_SAMPLE_RATE = 8_000
MODEL_SAMPLE_RATE = 16_000
MIN_INPUT_SAMPLES_16K = 4_000  # 0.25 seconds after resampling
MAX_INPUT_SAMPLES_16K = 960_000  # 60 seconds, front cap
RESAMPLE_WINDOW = ("kaiser", 5.0)
MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
BOOTSTRAP_RESAMPLES = 20_000
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class Call:
    call_id: str
    target: int
    split: str
    label_path: Path
    audio_path: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any], *, overwrite: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _require_training_path(path: Path, name: str) -> None:
    if "validation" in str(path).casefold():
        raise ValueError(f"M1 ECAPA probe refuses organizer Validation {name}: {path}")
    if not path.is_dir():
        raise FileNotFoundError(f"Training {name} directory is missing: {path}")


def load_split(path: Path) -> tuple[dict[str, str], str]:
    if not path.is_file():
        raise FileNotFoundError(f"split manifest is missing: {path}")
    digest = sha256_file(path)
    if digest != SPLIT_MANIFEST_SHA256:
        raise ValueError(f"split manifest SHA differs: {digest} != {SPLIT_MANIFEST_SHA256}")
    value = json.loads(path.read_text(encoding="utf-8"))
    train = value.get("train")
    valid = value.get("valid")
    if (
        not isinstance(train, list)
        or not isinstance(valid, list)
        or len(train) != TRAIN_CALLS
        or len(valid) != INTERNAL_VALID_CALLS
        or len(set(train)) != TRAIN_CALLS
        or len(set(valid)) != INTERNAL_VALID_CALLS
        or set(train) & set(valid)
        or not all(isinstance(item, str) and item for item in train + valid)
    ):
        raise ValueError("split manifest does not contain the fixed Training partition")
    return ({item: "train" for item in train} | {item: "valid" for item in valid}, digest)


def load_calls(
    label_dir: Path, audio_dir: Path, split_manifest: Path, limit: int | None = None
) -> tuple[list[Call], str]:
    _require_training_path(label_dir, "label")
    _require_training_path(audio_dir, "audio")
    split_by_id, split_digest = load_split(split_manifest)
    labels = sorted(label_dir.glob("*.json"), key=lambda item: item.name)
    wavs = sorted(audio_dir.glob("*.wav"), key=lambda item: item.name)
    label_ids = [item.stem for item in labels]
    wav_ids = [item.stem for item in wavs]
    expected_ids = set(split_by_id)
    if len(labels) != TOTAL_TRAINING_CALLS or len(wavs) != TOTAL_TRAINING_CALLS:
        raise ValueError(
            f"Training call count mismatch: labels={len(labels)}, wavs={len(wavs)}"
        )
    if len(set(label_ids)) != TOTAL_TRAINING_CALLS or set(label_ids) != expected_ids:
        raise ValueError("Training label IDs differ from the fixed split manifest")
    if len(set(wav_ids)) != TOTAL_TRAINING_CALLS or set(wav_ids) != expected_ids:
        raise ValueError("Training WAV IDs differ from the fixed split manifest")
    calls = [
        Call(
            call_id=label.stem,
            target=int(load_m1_training_target(label) == "F"),
            split=split_by_id[label.stem],
            label_path=label,
            audio_path=audio_dir / f"{label.stem}.wav",
        )
        for label in labels
    ]
    calls.sort(key=lambda item: item.call_id)
    if limit is not None:
        if not 1 <= limit <= len(calls):
            raise ValueError(f"--limit must be in [1, {len(calls)}]")
        # The canary is deterministic and contains both split values when
        # possible; it is never used for fitting.
        train = [item for item in calls if item.split == "train"]
        valid = [item for item in calls if item.split == "valid"]
        selected = train[: max(1, limit // 2)] + valid[: limit // 2]
        calls = (selected + [item for item in calls if item not in selected])[:limit]
    return calls, split_digest


def caller_wave_16k(call: Call) -> tuple[np.ndarray, dict[str, int | bool]]:
    """Build one caller-only waveform from permitted span boundaries."""
    audio = decode_wav(call.audio_path)
    spans = load_m1_feature_segments(call.label_path)
    caller_slices = preprocess_m1(audio, spans)
    if not caller_slices:
        raise ValueError(f"call has no speaker==1 span: {call.call_id}")
    joined = np.concatenate(caller_slices).astype(np.float32, copy=False)
    if joined.size < MIN_INPUT_SAMPLES_16K // 2:
        raise ValueError(f"caller span is shorter than 0.25 seconds: {call.call_id}")
    values = resample_poly(joined, up=2, down=1, window=RESAMPLE_WINDOW)
    values = np.asarray(values, dtype=np.float32)
    if values.size < MIN_INPUT_SAMPLES_16K:
        raise ValueError(f"resampled caller span is shorter than 0.25 seconds: {call.call_id}")
    capped = values.size > MAX_INPUT_SAMPLES_16K
    if capped:
        values = values[:MAX_INPUT_SAMPLES_16K]
    if not np.all(np.isfinite(values)):
        raise ValueError(f"non-finite resampled caller span: {call.call_id}")
    return values, {
        "caller_spans": sum(int(item.speaker == 1) for item in spans),
        "input_samples_8k": int(joined.size),
        "output_samples_16k": int(values.size),
        "front_capped": capped,
    }


def install_huggingface_compat() -> None:
    """Bridge SpeechBrain 1.0.3's fetch kwargs to Hub 1.x without downgrading HF."""
    import huggingface_hub

    original = huggingface_hub.hf_hub_download
    if getattr(original, "_dcc_sb_compat", False):
        return

    def compat(*args: Any, **kwargs: Any) -> Any:
        filename = kwargs.get("filename")
        if "use_auth_token" in kwargs:
            kwargs["token"] = kwargs.pop("use_auth_token")
        kwargs.pop("local_dir_use_symlinks", None)
        force_filename = kwargs.pop("force_filename", None)
        try:
            path = original(*args, **kwargs)
        except Exception as exc:
            # SpeechBrain treats the default custom.py as optional.  Hub 1.x
            # raises RemoteEntryNotFoundError rather than the old ValueError.
            if filename == "custom.py":
                raise ValueError("optional custom.py not present") from exc
            raise
        local_dir = kwargs.get("local_dir")
        if force_filename and local_dir:
            destination = Path(local_dir) / force_filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            if Path(path).resolve() != destination.resolve() and not destination.exists():
                shutil.copy2(path, destination)
            return str(destination)
        return path

    compat._dcc_sb_compat = True  # type: ignore[attr-defined]
    huggingface_hub.hf_hub_download = compat


def load_encoder(source: str, savedir: Path, device: str) -> tuple[Any, dict[str, str]]:
    install_huggingface_compat()
    from speechbrain.inference.speaker import EncoderClassifier

    model = EncoderClassifier.from_hparams(
        source=source,
        savedir=str(savedir),
        run_opts={"device": device},
    )
    model.eval()
    # ``EncoderClassifier.modules`` is the inherited nn.Module method; the
    # actual registered modules live behind the normal ``parameters()`` API.
    parameters = list(model.parameters())
    if not parameters:
        raise RuntimeError("SpeechBrain ECAPA exposes no encoder parameters")
    for parameter in parameters:
        parameter.requires_grad_(False)
    if any(parameter.requires_grad for parameter in parameters):
        raise RuntimeError("ECAPA encoder was not fully frozen")
    model_files = {
        item.name: sha256_file(item)
        for item in sorted(savedir.iterdir())
        if item.is_file() or item.is_symlink()
    }
    return model, model_files


def _encode_batch(model: Any, waves: Sequence[np.ndarray], device: str) -> np.ndarray:
    import torch

    maximum = max(max(int(wave.size), MIN_INPUT_SAMPLES_16K) for wave in waves)
    values = torch.zeros((len(waves), maximum), dtype=torch.float32, device=device)
    lengths = torch.empty((len(waves),), dtype=torch.float32, device=device)
    for index, wave in enumerate(waves):
        if wave.ndim != 1 or not wave.size:
            raise ValueError("ECAPA batch received an empty/non-vector waveform")
        values[index, : wave.size] = torch.from_numpy(wave).to(device)
        lengths[index] = float(wave.size) / float(maximum)
    with torch.inference_mode():
        embedding = model.encode_batch(values, lengths)
    if embedding.ndim == 3 and embedding.shape[1] == 1:
        embedding = embedding[:, 0, :]
    if embedding.ndim != 2 or not bool(torch.isfinite(embedding).all()):
        raise RuntimeError(f"invalid ECAPA embedding shape/values: {tuple(embedding.shape)}")
    return embedding.detach().float().cpu().numpy()


def _device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return requested


def model_smoke(model: Any, source: str, savedir: Path, device: str) -> dict[str, Any]:
    """Exercise resampling, finite output, repeat determinism, and reload parity."""
    import torch

    sine = np.sin(np.arange(8_000, dtype=np.float32) * (2.0 * np.pi * 220.0 / 8_000.0))
    resampled = np.asarray(resample_poly(sine, 2, 1, window=RESAMPLE_WINDOW), dtype=np.float32)
    if resampled.shape != (16_000,) or not np.all(np.isfinite(resampled)):
        raise RuntimeError("synthetic 8->16 kHz resample smoke failed")
    zeros = np.zeros(MIN_INPUT_SAMPLES_16K, dtype=np.float32)
    repeat = np.tile(resampled[:4_000], 4).astype(np.float32)
    before = _encode_batch(model, [resampled, zeros, repeat], device)
    again = _encode_batch(model, [resampled, zeros, repeat], device)
    if not np.array_equal(before, again):
        raise RuntimeError("ECAPA repeated inference is not deterministic")
    reload_model, _ = load_encoder(source, savedir, device)
    after = _encode_batch(reload_model, [resampled, zeros, repeat], device)
    max_abs = float(np.max(np.abs(before - after)))
    if not np.allclose(before, after, atol=1e-5, rtol=1e-4):
        raise RuntimeError(f"ECAPA save/reload embedding parity failed: {max_abs}")
    del reload_model
    return {
        "resample_input_samples_8k": 8_000,
        "resample_output_samples_16k": 16_000,
        "constant_short_input_samples": MIN_INPUT_SAMPLES_16K,
        "embedding_dimension": int(before.shape[1]),
        "finite": bool(np.all(np.isfinite(before))),
        "repeat_bitwise_equal": True,
        "reload_max_abs_error": max_abs,
        "reload_allclose": True,
    }


def actual_caller_canary(
    model: Any,
    source: str,
    savedir: Path,
    calls: Sequence[Call],
    device: str,
) -> dict[str, Any]:
    """Check ten real caller-only records before any full extraction."""
    import torch

    selected = list(calls[:10])
    if len(selected) < 10:
        raise ValueError("actual caller canary requires ten records")
    waves = [caller_wave_16k(call)[0] for call in selected]
    first = _encode_batch(model, waves, device)
    permutation = np.arange(len(waves), dtype=np.int64)[::-1]
    permuted = _encode_batch(model, [waves[int(index)] for index in permutation], device)
    restored = permuted[permutation]
    order_error = float(np.max(np.abs(first - restored)))
    if not np.allclose(first, restored, atol=1e-5, rtol=1e-5):
        raise RuntimeError(f"actual caller batch-order canary failed: {order_error}")
    cpu_gpu_error: float | None = None
    cpu_gpu_allclose: bool | None = None
    if device == "cuda":
        cpu_model, _ = load_encoder(source, savedir, "cpu")
        cpu_values = _encode_batch(cpu_model, waves, "cpu")
        cpu_gpu_error = float(np.max(np.abs(first - cpu_values)))
        cpu_gpu_allclose = bool(np.allclose(first, cpu_values, atol=1e-3, rtol=1e-4))
        if not cpu_gpu_allclose:
            raise RuntimeError(f"actual caller CPU/GPU canary failed: {cpu_gpu_error}")
        del cpu_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not np.all(np.isfinite(first)):
        raise RuntimeError("actual caller canary produced non-finite embeddings")
    return {
        "calls": [call.call_id for call in selected],
        "caller_only": True,
        "embedding_dimension": int(first.shape[1]),
        "batch_order_max_abs_error": order_error,
        "batch_order_allclose": True,
        "cpu_gpu_max_abs_error": cpu_gpu_error,
        "cpu_gpu_allclose": cpu_gpu_allclose,
        "finite": True,
    }


def write_terminal(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"terminal status already exists: {path}")
    atomic_json(path, payload, overwrite=False)


def extract_embeddings(
    model: Any,
    calls: list[Call],
    device: str,
    output_dir: Path,
    batch_size: int,
    embedding_dimension: int,
) -> tuple[Path, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    values_path = output_dir / "ecapa_embedding.npy"
    complete_path = output_dir / "ecapa_embedding.completed.npy"
    if values_path.exists() or complete_path.exists():
        raise FileExistsError(f"refusing to overwrite embedding cache in {output_dir}")
    values = np.lib.format.open_memmap(
        values_path, mode="w+", dtype=np.float32, shape=(len(calls), embedding_dimension)
    )
    completed = np.lib.format.open_memmap(
        complete_path, mode="w+", dtype=np.bool_, shape=(len(calls),)
    )
    completed[:] = False
    values.flush(); completed.flush()
    status_path = output_dir / "status.live.json"
    started = time.monotonic()
    total_capped = 0
    for begin in range(0, len(calls), batch_size):
        end = min(begin + batch_size, len(calls))
        waves: list[np.ndarray] = []
        for call in calls[begin:end]:
            wave, info = caller_wave_16k(call)
            total_capped += int(bool(info["front_capped"]))
            waves.append(wave)
        batch_embeddings = _encode_batch(model, waves, device)
        if batch_embeddings.shape != (end - begin, embedding_dimension):
            raise RuntimeError(f"ECAPA embedding batch shape mismatch: {batch_embeddings.shape}")
        values[begin:end] = batch_embeddings
        completed[begin:end] = True
        values.flush(); completed.flush()
        atomic_json(status_path, {
            "schema_version": 1,
            "status": "running",
            "phase": "embedding_extraction",
            "completed": end,
            "total": len(calls),
            "elapsed_seconds": time.monotonic() - started,
            "updated_at_utc": utc_now(),
            "pid": os.getpid(),
            "batch_size": batch_size,
            "front_capped_calls": total_capped,
        })
    if not bool(np.all(completed)) or not bool(np.all(np.isfinite(values))):
        raise RuntimeError("ECAPA extraction did not produce a finite complete cache")
    values.flush(); completed.flush()
    return values_path, {
        "rows": len(calls),
        "dimension": embedding_dimension,
        "completed": int(completed.sum()),
        "front_capped_calls": total_capped,
        "elapsed_seconds": time.monotonic() - started,
        "rows_per_second": len(calls) / max(time.monotonic() - started, 1e-9),
    }


def _fit_and_report(
    embedding_path: Path,
    calls: list[Call],
    report_path: Path,
    head_path: Path,
    baseline_path: Path | None,
    split_sha: str,
    model_files: dict[str, str],
    smoke: dict[str, Any],
    extraction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import binomtest

    values = np.load(embedding_path, mmap_mode="r")
    ids = np.asarray([call.call_id for call in calls])
    target = np.asarray([call.target for call in calls], dtype=np.uint8)
    split = np.asarray([call.split for call in calls])
    train_mask = split == "train"
    valid_mask = split == "valid"
    if int(train_mask.sum()) != TRAIN_CALLS or int(valid_mask.sum()) != INTERNAL_VALID_CALLS:
        raise ValueError("embedding calls do not cover the fixed train/internal-valid split")
    scaler = StandardScaler(with_mean=True, with_std=True)
    x_train = scaler.fit_transform(np.asarray(values[train_mask], dtype=np.float32))
    x_valid = scaler.transform(np.asarray(values[valid_mask], dtype=np.float32))
    head = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)
    head.fit(x_train, target[train_mask])
    probability = head.predict_proba(x_valid)[:, 1].astype(np.float64)
    valid_ids = ids[valid_mask]
    valid_target = target[valid_mask]
    prediction = probability >= 0.5
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "complete",
        "metric_class": "development_candidate_prefilter",
        "official_score": False,
        "fit_or_gradient_performed": True,
        "population": "Training internal valid",
        "split_manifest_sha256": split_sha,
        "train_calls": TRAIN_CALLS,
        "internal_valid_calls": INTERNAL_VALID_CALLS,
        "model": MODEL_SOURCE,
        "model_files_sha256": model_files,
        "embedding": {"path": str(embedding_path), "sha256": sha256_file(embedding_path), "dimension": int(values.shape[1])},
        "smoke": smoke,
        "extraction": extraction,
        "head": {
            "kind": "sklearn.linear_model.LogisticRegression",
            "solver": "lbfgs",
            "max_iter": 1000,
            "train_only_scaler": True,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_population_std": np.sqrt(scaler.var_).tolist(),
        },
        "candidate": {
            "correct": int(np.count_nonzero(prediction == valid_target)),
            "accuracy": float(np.mean(prediction == valid_target)),
            "positive_rate": float(np.mean(prediction)),
            "probability_min": float(probability.min()),
            "probability_max": float(probability.max()),
        },
    }
    if baseline_path is not None:
        base = np.load(baseline_path, allow_pickle=False)
        required = {"ids", "target", "probability"}
        if not required.issubset(base.files):
            raise ValueError("baseline NPZ lacks ids/target/probability")
        if not np.array_equal(base["ids"].astype(str), valid_ids.astype(str)):
            raise ValueError("baseline IDs are not aligned with ECAPA internal-valid rows")
        if not np.array_equal(base["target"].astype(np.uint8), valid_target):
            raise ValueError("baseline targets are not aligned with ECAPA internal-valid rows")
        base_probability = base["probability"].astype(np.float64)
        base_correct = (base_probability >= 0.5) == valid_target
        cand_correct = prediction == valid_target
        gain = int(np.count_nonzero(~base_correct & cand_correct))
        loss = int(np.count_nonzero(base_correct & ~cand_correct))
        discordant = gain + loss
        p_value = float(binomtest(gain, discordant, p=0.5, alternative="greater").pvalue) if discordant else 1.0
        deltas = cand_correct.astype(np.float64) - base_correct.astype(np.float64)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        bootstrap = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
        for begin in range(0, BOOTSTRAP_RESAMPLES, 500):
            count = min(500, BOOTSTRAP_RESAMPLES - begin)
            indices = rng.integers(0, len(deltas), size=(count, len(deltas)))
            bootstrap[begin:begin + count] = deltas[indices].mean(axis=1)
        report["paired_vs_baseline"] = {
            "baseline_path": str(baseline_path),
            "baseline_sha256": sha256_file(baseline_path),
            "baseline_correct": int(np.count_nonzero(base_correct)),
            "candidate_correct": int(np.count_nonzero(cand_correct)),
            "gain": gain,
            "loss": loss,
            "net": gain - loss,
            "discordant": discordant,
            "mcnemar_one_sided_exact_p": p_value,
            "call_cluster_bootstrap_seed": BOOTSTRAP_SEED,
            "call_cluster_bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "accuracy_delta_percentage_points_95_ci": [
                float(np.quantile(bootstrap, 0.025) * 100.0),
                float(np.quantile(bootstrap, 0.975) * 100.0),
            ],
            "candidate_only_correct_ids": valid_ids[~base_correct & cand_correct].tolist(),
            "baseline_only_correct_ids": valid_ids[base_correct & ~cand_correct].tolist(),
        }
    head_path.parent.mkdir(parents=True, exist_ok=True)
    if head_path.exists():
        raise FileExistsError(f"refusing to overwrite head: {head_path}")
    with head_path.open("xb") as handle:
        np.savez(
            handle,
            ids=valid_ids,
            target=valid_target,
            probability=probability,
            scaler_mean=scaler.mean_,
            scaler_population_std=np.sqrt(scaler.var_),
            coef=head.coef_,
            intercept=head.intercept_,
            metric_class=np.asarray("development_candidate_prefilter"),
            official_score=np.asarray(False),
        )
    report["head_artifact_sha256"] = sha256_file(head_path)
    atomic_json(report_path, report, overwrite=False)
    return report


def _preflight_baseline(path: Path, valid_calls: Sequence[Call]) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"baseline NPZ is missing: {path}")
    base = np.load(path, allow_pickle=False)
    if not {"ids", "target", "probability"}.issubset(base.files):
        raise ValueError("baseline NPZ lacks ids/target/probability")
    valid_ids = np.asarray([call.call_id for call in valid_calls if call.split == "valid"])
    valid_target = np.asarray([call.target for call in valid_calls if call.split == "valid"], dtype=np.uint8)
    if not np.array_equal(base["ids"].astype(str), valid_ids.astype(str)):
        raise ValueError("baseline IDs are not aligned with the fixed internal-valid rows")
    if not np.array_equal(base["target"].astype(np.uint8), valid_target):
        raise ValueError("baseline targets are not aligned with the fixed internal-valid rows")
    if base["probability"].shape != (INTERNAL_VALID_CALLS,):
        raise ValueError("baseline probability shape differs from the fixed internal-valid rows")


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size != M1_DEPLOYMENT_BATCH_SIZE:
        raise ValueError(
            f"ECAPA M1 probe batch_size must equal deployment contract {M1_DEPLOYMENT_BATCH_SIZE}"
        )
    device = _device(args.device)
    if args.probe_only and args.limit is None:
        args.limit = 10
    if args.limit is not None and not args.probe_only:
        raise ValueError("--limit is allowed only with --probe_only")
    if args.fit_only and args.probe_only:
        raise ValueError("--fit_only and --probe_only are mutually exclusive")
    if args.fit_only and args.limit is not None:
        raise ValueError("--limit is not allowed with --fit_only")
    if args.report.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.report}")
    if args.head.exists() and not args.probe_only:
        raise FileExistsError(f"refusing to overwrite head: {args.head}")
    if args.probe_only and args.head.exists():
        raise FileExistsError(f"refusing to overwrite canary head path: {args.head}")
    calls, split_sha = load_calls(args.label_dir, args.audio_dir, args.split_manifest, args.limit)
    if args.baseline_npz is not None:
        _preflight_baseline(args.baseline_npz, calls)
    if args.fit_only:
        if not args.embedding_path.is_file() or not args.embedding_completed.is_file():
            raise FileNotFoundError("fit-only requires a complete embedding and bitmap")
        values = np.load(args.embedding_path, mmap_mode="r")
        completed = np.load(args.embedding_completed, mmap_mode="r")
        if values.ndim != 2 or values.shape[0] != TOTAL_TRAINING_CALLS:
            raise ValueError(f"fit-only embedding shape differs: {values.shape}")
        if completed.shape != (TOTAL_TRAINING_CALLS,) or completed.dtype != np.bool_ or not bool(np.all(completed)):
            raise ValueError("fit-only embedding completion bitmap is incomplete or malformed")
        if not bool(np.all(np.isfinite(values))):
            raise ValueError("fit-only embedding contains non-finite values")
        if args.canary_report is None or not args.canary_report.is_file():
            raise FileNotFoundError("fit-only requires the completed actual-caller canary report")
        canary = json.loads(args.canary_report.read_text(encoding="utf-8"))
        if (
            canary.get("status") != "complete"
            or canary.get("official_score") is not False
            or canary.get("split_manifest_sha256") != split_sha
            or canary.get("actual_caller_canary", {}).get("finite") is not True
        ):
            raise ValueError("fit-only canary report is not a matching completed development canary")
        extraction_status = args.embedding_path.parent / "status.live.json"
        extraction = json.loads(extraction_status.read_text(encoding="utf-8")) if extraction_status.is_file() else {
            "rows": TOTAL_TRAINING_CALLS,
            "dimension": int(values.shape[1]),
            "completed": TOTAL_TRAINING_CALLS,
        }
        report = _fit_and_report(
            args.embedding_path,
            calls,
            args.report,
            args.head,
            args.baseline_npz,
            split_sha,
            dict(canary.get("model_files_sha256", {})),
            dict(canary.get("smoke", {})),
            extraction,
        )
        terminal = args.output_dir / "status.terminal.json"
        write_terminal(terminal, {
            "schema_version": 1,
            "status": "complete",
            "phase": "head_fit",
            "completed": TOTAL_TRAINING_CALLS,
            "total": TOTAL_TRAINING_CALLS,
            "elapsed_seconds": 0.0,
            "updated_at_utc": utc_now(),
            "pid": os.getpid(),
            "report_sha256": sha256_file(args.report),
            "embedding_sha256": sha256_file(args.embedding_path),
        })
        return report
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.probe_only:
        raise FileExistsError(f"ECAPA output directory is not empty: {args.output_dir}")
    model, model_files = load_encoder(args.model_source, args.model_savedir, device)
    smoke = model_smoke(model, args.model_source, args.model_savedir, device)
    canary = actual_caller_canary(model, args.model_source, args.model_savedir, calls, device)
    if args.probe_only:
        report = {
            "schema_version": 1,
            "status": "complete",
            "metric_class": "development_candidate_prefilter",
            "official_score": False,
            "phase": "actual_caller_only_canary",
            "calls": len(calls),
            "split_manifest_sha256": split_sha,
            "caller_only": True,
            "model_source": args.model_source,
            "model_files_sha256": model_files,
            "device": device,
            "batch_size": args.batch_size,
            "smoke": smoke,
            "actual_caller_canary": canary,
        }
        atomic_json(args.report, report, overwrite=False)
        return report
    started = time.monotonic()
    terminal = args.output_dir / "status.terminal.json"
    try:
        embedding_path, extraction = extract_embeddings(
            model, calls, device, args.output_dir, args.batch_size, int(smoke["embedding_dimension"])
        )
        report = _fit_and_report(
            embedding_path,
            calls,
            args.report,
            args.head,
            args.baseline_npz,
            split_sha,
            model_files,
            smoke,
            extraction,
        )
        write_terminal(terminal, {
            "schema_version": 1,
            "status": "complete",
            "phase": "head_fit",
            "completed": len(calls),
            "total": len(calls),
            "elapsed_seconds": time.monotonic() - started,
            "updated_at_utc": utc_now(),
            "pid": os.getpid(),
            "report_sha256": sha256_file(args.report),
            "embedding_sha256": sha256_file(embedding_path),
        })
        return report
    except Exception as exc:
        if not terminal.exists():
            write_terminal(terminal, {
                "schema_version": 1,
                "status": "failed",
                "phase": "exception",
                "completed": 0,
                "total": len(calls),
                "elapsed_seconds": time.monotonic() - started,
                "updated_at_utc": utc_now(),
                "pid": os.getpid(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            })
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--label_dir", type=Path, default=TRAIN_LABEL_DIR)
    parser.add_argument("--audio_dir", type=Path, default=TRAIN_AUDIO_DIR)
    parser.add_argument("--split_manifest", type=Path, default=Path("outputs/split_manifest.json"))
    parser.add_argument("--model_source", default=MODEL_SOURCE)
    parser.add_argument("--model_savedir", type=Path, default=Path("outputs/m1_ecapa_model"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/m1_ecapa_frozen_probe"))
    parser.add_argument("--report", type=Path, default=Path("outputs/m1_ecapa_frozen_probe/report.json"))
    parser.add_argument("--head", type=Path, default=Path("outputs/m1_ecapa_frozen_probe/head.npz"))
    parser.add_argument("--embedding_path", type=Path,
                        help="existing complete embedding for --fit_only")
    parser.add_argument("--embedding_completed", type=Path,
                        help="existing completion bitmap for --fit_only")
    parser.add_argument("--canary_report", type=Path,
                        help="completed actual-caller canary for --fit_only")
    parser.add_argument("--baseline_npz", type=Path)
    parser.add_argument("--batch_size", type=int, default=M1_DEPLOYMENT_BATCH_SIZE)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--probe_only", action="store_true")
    parser.add_argument("--fit_only", action="store_true",
                        help="fit the train-only head from an existing complete embedding cache")
    args = parser.parse_args(argv)
    if args.fit_only:
        if args.embedding_path is None:
            args.embedding_path = args.output_dir / "ecapa_embedding.npy"
        if args.embedding_completed is None:
            args.embedding_completed = args.output_dir / "ecapa_embedding.completed.npy"
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
