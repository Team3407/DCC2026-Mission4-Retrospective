"""Compare frozen SSL representations on the fixed 600-call M2 sample.

Embedding extraction is deliberately target-free.  Speaker targets are loaded
only after cached embeddings have been written, mirroring the narrow M2 loader
contract used by the handcrafted feature pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/dcc_matplotlib_cache")

import numpy as np
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoFeatureExtractor, AutoModel

from src.common import OUTPUT_DIR, TRAIN_AUDIO_DIR, write_json


SAMPLE_RATE = 8_000
SSL_SAMPLE_RATE = 16_000
MAX_SECONDS = 4.0
DEFAULT_LAYERS = (1, 2, 3, 4, 6, 8, 12)


def linear_upsample_8k_to_16k(samples: np.ndarray, max_seconds: float = MAX_SECONDS) -> np.ndarray:
    """Use the exact linear-interpolation policy from the wav2vec2 probe."""
    signal = np.asarray(samples, dtype=np.float32).reshape(-1)
    if signal.size == 0:
        return np.zeros(1, dtype=np.float32)
    signal = signal[: int(max_seconds * SAMPLE_RATE)]
    positions = np.linspace(0, signal.size - 1, int(signal.size * 2))
    return np.interp(positions, np.arange(signal.size), signal).astype(np.float32)


def _sample_hash(meta: np.ndarray) -> str:
    digest = hashlib.sha256()
    for call_id, _, start_ms, end_ms in meta:
        digest.update(f"{call_id}\t{int(start_ms)}\t{int(end_ms)}\n".encode("utf-8"))
    return digest.hexdigest()


def _load_segments(meta: np.ndarray, audio_dir: Path) -> list[np.ndarray]:
    audio_by_id = {path.stem: path for path in audio_dir.glob("*.wav")}
    segments: list[np.ndarray] = []
    current_id: str | None = None
    signal: np.ndarray | None = None
    sample_rate = 0
    for call_id_raw, _, start_raw, end_raw in meta:
        call_id = str(call_id_raw)
        if call_id != current_id:
            signal, sample_rate = sf.read(audio_by_id[call_id], dtype="float32")
            if sample_rate != SAMPLE_RATE or signal.ndim != 1:
                raise ValueError(f"expected 8 kHz mono WAV: {audio_by_id[call_id]}")
            current_id = call_id
        assert signal is not None
        begin = int(int(start_raw) / 1000.0 * sample_rate)
        end = int(int(end_raw) / 1000.0 * sample_rate)
        segment = signal[begin : min(end, signal.size)]
        if segment.size < 400:
            raise ValueError(f"cached sample contains a segment below the original 400-sample cutoff: {call_id}")
        segments.append(segment)
    return segments


def extract_embeddings(
    model_name: str,
    meta: np.ndarray,
    audio_dir: Path,
    cache_dir: Path,
    layers: tuple[int, ...],
    batch_size: int,
    device_name: str,
) -> dict[int, Path]:
    """Extract mean+std hidden-state embeddings without accepting targets."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = model_name.replace("/", "_").replace("-", "_")
    paths = {layer: cache_dir / f"{prefix}_L{layer}.npy" for layer in layers}
    expected_shape = (len(meta), 1536)
    if all(path.exists() and np.load(path, mmap_mode="r").shape == expected_shape for path in paths.values()):
        print(f"reusing cached {model_name} embeddings", flush=True)
        return paths

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device_name).eval()
    layers = tuple(layer for layer in layers if layer <= int(model.config.num_hidden_layers))
    if not layers:
        raise ValueError("no requested layer exists in model")
    segments = _load_segments(meta, audio_dir)
    partial_paths = {layer: paths[layer].with_suffix(".npy.partial") for layer in layers}
    resumable = all(path.exists() and np.load(path, mmap_mode="r").shape == expected_shape for path in partial_paths.values())
    if resumable:
        outputs = {layer: np.load(path, mmap_mode="r+") for layer, path in partial_paths.items()}
        filled_by_layer = []
        for array in outputs.values():
            filled_by_layer.append(np.any(array != 0.0, axis=1))
        if any(not np.array_equal(filled_by_layer[0], item) for item in filled_by_layer[1:]):
            raise RuntimeError("partial SSL layers disagree on completed rows")
        filled = filled_by_layer[0]
        resume_at = int(filled.sum())
        print(f"resuming {model_name} at segment {resume_at:,}/{len(meta):,}", flush=True)
    else:
        outputs = {
            layer: np.lib.format.open_memmap(
                partial_paths[layer], mode="w+", dtype=np.float32, shape=expected_shape
            )
            for layer in layers
        }
        resume_at = 0
        filled = np.zeros(len(meta), dtype=bool)
    # Length bucketing greatly reduces padding while original row indices keep
    # exact key alignment. Arbitrary completed rows remain safely resumable.
    pending = np.flatnonzero(~filled)
    pending = pending[np.argsort([min(len(segments[index]), int(MAX_SECONDS * SAMPLE_RATE)) for index in pending])]
    started = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(pending), batch_size):
            row_indices = pending[offset : offset + batch_size]
            batch = [linear_upsample_8k_to_16k(segments[index]) for index in row_indices]
            width = max(len(item) for item in batch)
            padded = np.zeros((len(batch), width), dtype=np.float32)
            attention = np.zeros((len(batch), width), dtype=np.int64)
            for row, item in enumerate(batch):
                padded[row, : len(item)] = item
                attention[row, : len(item)] = 1
            encoded = feature_extractor(
                list(padded), sampling_rate=SSL_SAMPLE_RATE, return_tensors="pt", padding=True
            )
            input_values = encoded["input_values"].to(device_name)
            attention_mask = torch.as_tensor(attention, device=device_name)
            result = model(input_values, attention_mask=attention_mask, output_hidden_states=True)
            frame_lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1)).cpu().numpy()
            for layer in layers:
                hidden = result.hidden_states[layer].detach().cpu().numpy()
                for row, frame_length in enumerate(frame_lengths):
                    frames = hidden[row, : max(1, int(frame_length))]
                    outputs[layer][row_indices[row]] = np.concatenate((frames.mean(0), frames.std(0)))
            if offset == 0 or (offset // batch_size) % 40 == 0:
                for array in outputs.values():
                    array.flush()
                elapsed = time.monotonic() - started
                processed_this_run = min(offset + len(batch), len(pending))
                completed = resume_at + processed_this_run
                eta = elapsed / processed_this_run * (len(segments) - completed)
                print(
                    f"{model_name}: {completed:,}/{len(segments):,} segments, "
                    f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
                    flush=True,
                )
    for layer, array in outputs.items():
        array.flush()
        del array
        paths[layer].with_suffix(".npy.partial").replace(paths[layer])
    return paths


def _fit_probe(features: np.ndarray, target: np.ndarray, valid_mask: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    scaler = StandardScaler().fit(features[~valid_mask])
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=42)
    model.fit(scaler.transform(features[~valid_mask]), target[~valid_mask])
    probability = model.predict_proba(scaler.transform(features[valid_mask]))[:, 1]
    return {
        "accuracy": float(accuracy_score(target[valid_mask], probability >= 0.5)),
        "roc_auc": float(roc_auc_score(target[valid_mask], probability)),
        "train_rows": int((~valid_mask).sum()),
        "valid_rows": int(valid_mask.sum()),
        "head": "StandardScaler + LogisticRegression(C=1.0, seed=42)",
    }, probability


def _handcrafted_rows(meta: np.ndarray, feature_dir: Path) -> np.ndarray:
    metadata = json.loads((feature_dir / "metadata.json").read_text(encoding="utf-8"))
    call_ids = metadata["call_ids"]
    call_indices = np.load(feature_dir / "m2_call_idx.npy", mmap_mode="r")
    starts = np.load(feature_dir / "start_ms.npy", mmap_mode="r")
    ends = np.load(feature_dir / "end_ms.npy", mmap_mode="r")
    selected_calls = {str(row[0]) for row in meta}
    selected = np.asarray([call_ids[int(index)] in selected_calls for index in call_indices])
    rows = np.flatnonzero(selected)
    lookup = {
        (call_ids[int(call_indices[row])], int(starts[row]), int(ends[row])): int(row)
        for row in rows
    }
    result = np.asarray(
        [lookup[(str(call_id), int(start), int(end))] for call_id, _, start, end in meta], dtype=np.int64
    )
    if len(set(result.tolist())) != len(result):
        raise RuntimeError("SSL sample keys did not join one-to-one with handcrafted cache")
    return result


def compare(
    meta_path: Path,
    target_path: Path,
    valid_mask_path: Path,
    feature_dir: Path,
    audio_dir: Path,
    cache_dir: Path,
    output_path: Path,
    batch_size: int,
    device_name: str,
) -> dict[str, Any]:
    meta = np.load(meta_path, allow_pickle=True)
    target = np.load(target_path).astype(np.uint8)
    valid_mask = np.load(valid_mask_path).astype(bool)
    if len(meta) != len(target) or len(target) != len(valid_mask):
        raise ValueError("sample metadata, target, and split mask lengths differ")
    sample_hash = _sample_hash(meta)

    wavlm_paths = extract_embeddings(
        "microsoft/wavlm-base-plus",
        meta,
        audio_dir,
        cache_dir,
        DEFAULT_LAYERS,
        batch_size,
        device_name,
    )
    rows = _handcrafted_rows(meta, feature_dir)
    handcrafted_all = np.load(feature_dir / "m2_features.npy", mmap_mode="r")
    handcrafted_target = np.load(feature_dir / "m2_target.npy", mmap_mode="r")
    if not np.array_equal(target, handcrafted_target[rows]):
        raise RuntimeError("target mismatch after key-based handcrafted join")
    handcrafted_metrics, handcrafted_probability = _fit_probe(handcrafted_all[rows], target, valid_mask)

    representations: dict[str, dict[str, Any]] = {"handcrafted_153": handcrafted_metrics}
    probabilities: dict[str, np.ndarray] = {"handcrafted_153": handcrafted_probability}
    for layer in (4, 8, 12):
        path = Path(f"tmp/w2v_L{layer}.npy")
        metrics, probability = _fit_probe(np.load(path, mmap_mode="r"), target, valid_mask)
        name = f"facebook/wav2vec2-base:L{layer}"
        representations[name] = metrics
        probabilities[name] = probability
    for layer, path in sorted(wavlm_paths.items()):
        metrics, probability = _fit_probe(np.load(path, mmap_mode="r"), target, valid_mask)
        name = f"microsoft/wavlm-base-plus:L{layer}"
        representations[name] = metrics
        probabilities[name] = probability

    ensemble: dict[str, dict[str, Any]] = {}
    for name, probability in probabilities.items():
        if name == "handcrafted_153":
            continue
        averaged = 0.5 * (probability + handcrafted_probability)
        ensemble[name] = {
            "accuracy": float(accuracy_score(target[valid_mask], averaged >= 0.5)),
            "roc_auc": float(roc_auc_score(target[valid_mask], averaged)),
            "weights": {name: 0.5, "handcrafted_153": 0.5},
        }

    candidates = [name for name in ensemble if name.endswith(":L4") or name.startswith("microsoft/wavlm")]
    winner = max(candidates, key=lambda name: (ensemble[name]["accuracy"], ensemble[name]["roc_auc"]))
    model_name, layer_text = winner.rsplit(":L", 1)
    report = {
        "experiment": "P1-A frozen SSL comparison",
        "sample_calls": len({str(row[0]) for row in meta}),
        "sample_segments": len(meta),
        "sample_seed": 42,
        "sample_key_sha256": sample_hash,
        "split": "fixed call-level split inherited from outputs/split_manifest.json",
        "upsampling": "8 kHz to 16 kHz linear interpolation; max 4.0 seconds",
        "device": device_name,
        "representations": representations,
        "probability_mean_ensembles": ensemble,
        "winner_for_full_extraction": {
            "model": model_name,
            "layer": int(layer_text),
            "selection_metric": "handcrafted probability-ensemble accuracy, then AUC",
            **ensemble[winner],
        },
    }
    write_json(output_path, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, default=Path("tmp/w2v_meta.npy"))
    parser.add_argument("--target", type=Path, default=Path("tmp/w2v_y.npy"))
    parser.add_argument("--valid_mask", type=Path, default=Path("tmp/w2v_isva.npy"))
    parser.add_argument("--feature_dir", type=Path, default=OUTPUT_DIR / "features")
    parser.add_argument("--audio_dir", type=Path, default=TRAIN_AUDIO_DIR)
    parser.add_argument("--cache_dir", type=Path, default=OUTPUT_DIR / "ssl_sample")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "ssl_model_comparison.json")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    torch.set_num_threads(args.threads)
    report = compare(
        args.meta,
        args.target,
        args.valid_mask,
        args.feature_dir,
        args.audio_dir,
        args.cache_dir,
        args.output,
        args.batch_size,
        device,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
