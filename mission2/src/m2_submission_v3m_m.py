"""Mission 2 submission inference for V3M-M: p = 0.63 * V0 + 0.37 * Whisper-medium.

V0 is the nested frontier ZIP (w2v-BERT + 660 Hz WavLM-rich, rich averaged in for
utterances <= 1000 ms). Whisper-medium reads the same [startAt, endAt] span. The
final label is fixed at ``p >= 0.5``. The arithmetic is the one used for the
official Validation run of ZIP ``aae9b2cf...``; the shared-server operating checks
of that run (GPU model, run-status files, sealed side contracts, exact Validation
row counts) are not part of this module.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

THRESHOLD = 0.5
V0_WEIGHT = 0.63
MEDIUM_WEIGHT = 0.37
W2V_BATCH = 8          # V0 w2v branch batch (part of the trained feature contract)
RICH_BATCH = 16        # V0 rich branch batch
WHISPER_BATCH = 16     # M2 deployment batch
TORCH_THREADS = 2      # CPU thread count of the official run
SHORT_CUTOFF_MS = 1000
NESTED_FRONTIER_MEMBER = "frontier/m2_frontier_v0.zip"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _label_rows(audio_dir: Path, label_dir: Path):
    """Timing-only rows: (call_id, wav path, startAt, endAt). Only startAt/endAt leave the loader."""
    from .loaders import load_m2_feature_spans

    rows = []
    for label_path in sorted(label_dir.glob("*.json"), key=lambda p: p.name.encode("utf-8")):
        audio_path = audio_dir / f"{label_path.stem}.wav"
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        for span in load_m2_feature_spans(label_path):
            if span.start_ms < 0 or span.end_ms <= span.start_ms:
                raise ValueError(f"invalid span in {label_path.name}: {span.start_ms}, {span.end_ms}")
            rows.append((label_path.stem, str(audio_path), span.start_ms, span.end_ms))
    if not rows:
        raise ValueError("no utterances found")
    return rows


def _probabilities(values, name: str, n: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (n,) or not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
        raise ValueError(f"{name} must be {n} finite probabilities in [0,1]")
    return array


def _extract(archive: zipfile.ZipFile, member: str, root: Path) -> Path:
    destination = root / member
    destination.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as source, destination.open("xb") as target:
        while block := source.read(1 << 20):
            target.write(block)
    return destination


def run_v0(frontier_zip: Path, rows, work: Path, log) -> np.ndarray:
    """Nested V0: w2v-BERT (batch 8) and 660 Hz WavLM-rich + LightGBM (batch 16), 1 s gate."""
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    from . import m2_w2v_660hz_ensemble_inference as backend

    root = work / "frontier"
    with zipfile.ZipFile(frontier_zip) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("deployment_variant") != backend.DURATION_VARIANT:
            raise ValueError("nested V0 ZIP has an unexpected deployment variant")
        if manifest.get("duration_gate") != backend.duration_gate_manifest():
            raise ValueError("nested V0 duration gate differs from the fixed 1 s rule")
        for name, expected in manifest["payload_sha256"].items():
            payload = archive.read(name)
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"nested V0 payload SHA mismatch: {name}")
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    sys.path.insert(0, str(root))
    try:
        backend.duration_route_canary()
        from model_backend import AudioCache, FreshModel, Row, _batch_rows, _bucket_batches
        from w2v_model import W2VBertForRoleClassification
        import lightgbm as lgb
        from m2_660hz_features import auxiliary_features, run_canary, span_bounds

        v0_rows = [Row(call_id, path, start, end, 0) for call_id, path, start, end in rows]
        total = len(v0_rows)

        # w2v-BERT branch
        p_w2v = np.full(total, np.nan, dtype=np.float64)
        wmodel = W2VBertForRoleClassification.from_pretrained(root / "model" / "w2v", local_files_only=True).to("cuda").eval()
        wproc = AutoFeatureExtractor.from_pretrained(root / "model" / "w2v", local_files_only=True)
        wcache: dict = {}
        log(f"V0 w2v start rows={total}")
        with torch.inference_mode():
            for n in range(0, total, W2V_BATCH):
                batch = v0_rows[n:n + W2V_BATCH]
                waves = []
                for row in batch:
                    if row.audio_path not in wcache:
                        wcache[row.audio_path] = backend.read_audio8(row.audio_path)
                    waves.append(backend.w2v_wave(row, wcache))
                encoded = wproc(waves, sampling_rate=16000, padding=True, return_attention_mask=True, return_tensors="pt")
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = wmodel(input_features=encoded["input_features"].cuda(),
                                    attention_mask=encoded["attention_mask"].cuda()).logits.float()
                p_w2v[n:n + len(batch)] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                if (n // W2V_BATCH) % 2000 == 0:
                    log(f"V0 w2v {min(n + W2V_BATCH, total)}/{total}")
        del wmodel, wproc, wcache
        torch.cuda.empty_cache()

        # 660 Hz WavLM-rich branch
        p_rich = np.full(total, np.nan, dtype=np.float64)
        model_dir = root / "model" / "base"
        model = FreshModel(WavLMModel.from_pretrained(model_dir, local_files_only=True))
        payload = torch.load(root / "model" / "joint_checkpoint.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to("cuda").eval()
        processor = AutoFeatureExtractor.from_pretrained(model_dir, local_files_only=True)
        booster = lgb.Booster(model_file=str(root / "model" / "lightgbm.txt"))
        run_canary()
        cache = AudioCache()
        batches = _bucket_batches(v0_rows, RICH_BATCH)
        log(f"V0 rich start batches={len(batches)}")
        for number, indices in enumerate(batches, 1):
            values, mask, _ = _batch_rows(v0_rows, indices, cache, processor, "cuda")
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pooled, embedding, _, _ = model(values, mask)
            merged = torch.cat((pooled.float(), embedding.float()), 1).cpu().numpy()
            auxiliary = []
            for index in indices:
                row = v0_rows[index]
                audio = cache.get(row.audio_path)
                start, end = span_bounds(row.start_ms, row.end_ms, audio.size)
                auxiliary.append(auxiliary_features(audio[start:end].astype(np.float32) / 32768.0, row.end_ms - row.start_ms))
            p_rich[np.asarray(indices)] = booster.predict(np.concatenate((merged, np.asarray(auxiliary, dtype=np.float32)), 1))
            if number % 1000 == 0:
                log(f"V0 rich {number}/{len(batches)}")
        del model, payload, booster
        torch.cuda.empty_cache()
    finally:
        sys.path.remove(str(root))
    p_w2v = _probabilities(p_w2v, "p_w2v", total)
    p_rich = _probabilities(p_rich, "p_660hz_rich", total)
    duration = np.asarray([end - start for _, _, start, end in rows], dtype=np.int64)
    p_ref = np.where(duration <= SHORT_CUTOFF_MS, 0.5 * p_w2v + 0.5 * p_rich, p_w2v)
    return _probabilities(p_ref, "p_ref", total)


def run_medium(work: Path, manifest: dict, rows, audio_dir: Path, label_dir: Path, log) -> np.ndarray:
    """Whisper-medium (window B, batch 16) over the same timing spans."""
    from . import m2_whisper_feasibility_v2 as frontend
    from .m2_whisper_deployment import run_whisper_medium
    from .submission_inference_m2_whisper import load_whisper_payload

    payload = load_whisper_payload(work, "M", manifest)
    whisper_rows = [frontend.Row(call_id, start, end, 0) for call_id, _, start, end in rows]
    keys = [(call_id, start, end) for call_id, _, start, end in rows]
    log("Whisper-medium start")
    result = run_whisper_medium(payload, audio_dir=audio_dir, label_dir=label_dir,
                                batch_size=WHISPER_BATCH, device="cuda", threads=TORCH_THREADS,
                                row_data=(whisper_rows, keys))
    if result["row_keys"] != keys:
        raise ValueError("Whisper-medium row order differs")
    return _probabilities(result["p_M"], "p_M", len(rows))


def run(audio_dir: Path, label_dir: Path, ckpt_path: Path, output: Path,
        probabilities_out: Path | None = None, log=print) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Mission 2 V3M-M inference needs a CUDA GPU")
    torch.set_num_threads(TORCH_THREADS)
    from .m2_whisper_contract import NESTED_FRONTIER_SHA256
    from .m2_whisper_deployment import load_manifest_from_zip

    manifest, checkpoint_sha = load_manifest_from_zip(ckpt_path)   # member SHA / spec checks
    if manifest.get("run_variant") != "V3M-M" or manifest.get("applied_threshold") != THRESHOLD:
        raise ValueError("checkpoint is not the V3M-M (threshold 0.5) ZIP")
    rows = _label_rows(Path(audio_dir), Path(label_dir))
    log(f"rows={len(rows)} calls={len({row[0] for row in rows})} checkpoint={checkpoint_sha}")
    with tempfile.TemporaryDirectory(prefix="m2_v3m_m_") as temp_name:
        work = Path(temp_name)
        with zipfile.ZipFile(ckpt_path) as archive:
            frontier_zip = _extract(archive, NESTED_FRONTIER_MEMBER, work)
            for name in archive.namelist():
                if name.startswith("whisper_M/"):
                    _extract(archive, name, work)
        if _sha256(frontier_zip) != NESTED_FRONTIER_SHA256:
            raise ValueError("nested V0 ZIP SHA mismatch")
        p_ref = run_v0(frontier_zip, rows, work, log)
        p_m = run_medium(work, manifest, rows, Path(audio_dir), Path(label_dir), log)
    p_final = _probabilities(V0_WEIGHT * p_ref + MEDIUM_WEIGHT * p_m, "p_final", len(rows))
    labels = (p_final >= THRESHOLD).astype(np.uint8)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["audio file name", "startAt", "endAt", "speaker"])
        for (call_id, _, start, end), label in zip(rows, labels.tolist(), strict=True):
            writer.writerow([f"{call_id}.wav", start, end, int(label)])
    if probabilities_out is not None:
        Path(probabilities_out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(probabilities_out,
                 audio_name=np.asarray([f"{row[0]}.wav" for row in rows]),
                 start_ms=np.asarray([row[2] for row in rows], dtype=np.int64),
                 end_ms=np.asarray([row[3] for row in rows], dtype=np.int64),
                 p_final=p_final, p_ref=p_ref, p_M=p_m)
    return {"rows": len(rows), "output": str(output), "checkpoint_sha256": checkpoint_sha,
            "threshold": THRESHOLD, "formula": "0.63*p_V0+0.37*p_medium",
            "predicted_caller": int(labels.sum())}
