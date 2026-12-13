"""V0/V1/V2 adapters for the fixed-threshold Mission 2 Whisper experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from . import m2_whisper_feasibility_v2 as frontend
from .m2_whisper_contract import (
    FIXED_DECISION_THRESHOLD, FRONTIER_DEPLOYMENT_VARIANT,
    FRONTIER_RUNTIME_SETTINGS, NESTED_FRONTIER_MEMBER,
    NESTED_FRONTIER_SHA256, VARIANT_NPZ_MEMBERS,
    WHISPER_MEDIUM_BLEND_SPEC_MEMBER,
    fixed_decision_label,
    validate_frontier_allowlist, validate_variant_manifest,
    validate_whisper_manifest_contract, variant_manifest_payload,
)

ROOT = Path(__file__).resolve().parents[1]
FRONTIER_BACKEND = ROOT / "src/m2_w2v_660hz_ensemble_inference.py"
INFERENCE_ENTRYPOINT = ROOT / "mission2/inference.py"
FRONTEND_SOURCE = ROOT / "src/m2_whisper_feasibility_v2.py"
SUBMISSION_INFERENCE = ROOT / "src/submission_inference_m2_whisper.py"
SNAPSHOT_PROTOCOL = ROOT / "outputs/m1_whisper_frozen_probe_protocol_20260921.json"
CALLS = 3_640
ROWS = 111_947
DEPLOYMENT_BATCH_SIZE = 16
HEARTBEAT_INTERVAL_SECONDS = 30.0


class DeploymentProgress:
    """Atomic live status and append-only log for a long V0/V1/V2 run."""

    def __init__(self, *, status_out: str | Path, pid_out: str | Path,
                 terminal_status_out: str | Path, run_log: str | Path, device: str):
        self.status_path = Path(status_out)
        self.pid_path = Path(pid_out)
        self.terminal_path = Path(terminal_status_out)
        self.log_path = Path(run_log)
        paths = (self.status_path, self.pid_path, self.terminal_path, self.log_path)
        if len(set(paths)) != len(paths) or any(path.exists() for path in paths):
            raise FileExistsError("deployment lifecycle outputs must be distinct and new")
        self.device = device
        self.started = time.monotonic()
        self.phase = "dispatch"
        self.completed = 0
        self.total = 1
        self._last_status = 0.0
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._log_handle = None
        self._heartbeat_thread = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("x", encoding="utf-8")
        frontend.atomic_json(self.pid_path, {
            "schema_version": 1, "pid": os.getpid(),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }, write_once=True)
        self._write_status(force=True)
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat, name="m2-deployment-heartbeat", daemon=True,
        )
        self._heartbeat_thread.start()
        self.log(f"run_started device={self.device}")

    def _heartbeat(self) -> None:
        while not self._stop.wait(HEARTBEAT_INTERVAL_SECONDS):
            self._write_status(force=True)
            self.log(f"heartbeat phase={self.phase} step={self.completed}/{self.total}")

    def _write_status(self, *, force: bool = False, status: str = "running") -> None:
        with self._lock:
            now = time.monotonic()
            if not force and now - self._last_status < 30.0 and self.completed < self.total:
                return
            elapsed = now - self.started
            rate = self.completed / elapsed if elapsed > 0 and self.completed else None
            remaining = ((self.total - self.completed) / rate
                         if rate and self.completed < self.total else None)
            frontend.atomic_json(self.status_path, {
                "schema_version": 1, "status": status, "phase": self.phase,
                "step": self.completed, "completed": self.completed, "total": self.total,
                "elapsed_seconds": elapsed,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "pid": os.getpid(), "resource": frontend.resource_snapshot(self.device),
                "throughput_per_second": rate,
                "estimated_remaining_seconds": remaining,
            })
            self._last_status = now

    def log(self, message: str) -> None:
        with self._lock:
            if self._log_handle is not None:
                stamp = datetime.now(timezone.utc).isoformat()
                self._log_handle.write(f"{stamp} {message.rstrip()}\n")
                self._log_handle.flush()

    def phase_start(self, name: str, total: int) -> None:
        with self._lock:
            self.phase = name
            self.completed = 0
            self.total = max(1, int(total))
            self.log(f"phase_start phase={name} total={self.total}")
        self._write_status(force=True)

    def step(self, completed: int) -> None:
        with self._lock:
            self.completed = int(completed)
            finished = self.completed >= self.total
        self._write_status(force=finished)
        if finished or self.completed % 64 == 0:
            self.log(f"phase_progress phase={self.phase} step={self.completed}/{self.total}")

    def finish(self, status: str, detail: str | None = None) -> None:
        if status not in {"completed", "failed"}:
            raise ValueError("terminal deployment status must be completed or failed")
        self._stop.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=5.0)
        with self._lock:
            self.phase = "terminal"
            self._write_status(force=True, status=status)
            frontend.atomic_json(self.terminal_path, {
                "schema_version": 1, "status": status, "phase": "terminal",
                "elapsed_seconds": time.monotonic() - self.started,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "pid": os.getpid(), "detail": detail,
            }, write_once=True)
            self.log(f"terminal status={status} detail={detail or ''}")
            if self._log_handle is not None:
                self._log_handle.close()
                self._log_handle = None


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if type(value) is not dict:
        raise ValueError(f"expected JSON object: {path}")
    return value


def read_verified_contract(path: str | Path) -> tuple[dict[str, Any], str]:
    source = Path(path)
    digest = sha256_file(source)
    sidecar = Path(f"{source}.sha256")
    if sidecar.read_text(encoding="utf-8").split() != [digest, source.name]:
        raise ValueError(f"contract sidecar mismatch: {source}")
    return _read_json(source), digest


def _write_once_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    with Path(f"{path}.sha256").open("x", encoding="utf-8") as handle:
        handle.write(f"{digest}  {path.name}\n")
        handle.flush()
        os.fsync(handle.fileno())
    return digest


def write_contract_files(
    output_dir: str | Path, *, dispatcher_path: str | Path = INFERENCE_ENTRYPOINT,
) -> dict[str, str]:
    """Create sealed-contract candidates. Tests call this only inside a temp dir."""
    from .m2_whisper_contract import frontier_allowlist_payload

    out = Path(output_dir)
    backend_sha = sha256_file(FRONTIER_BACKEND)
    adapter_sha = sha256_file(Path(__file__))
    dispatcher_sha = sha256_file(dispatcher_path)
    allowlist = frontier_allowlist_payload(
        backend_sha256=backend_sha, adapter_sha256=adapter_sha,
        dispatcher_sha256=dispatcher_sha,
    )
    records = {"frontier_allowlist.json": allowlist}
    for variant in ("V1-A", "V1-B", "V2"):
        records[f"{variant.lower().replace('-', '_')}_variant_manifest.json"] = variant_manifest_payload(variant)
    return {name: _write_once_json(out / name, value) for name, value in records.items()}


def v0_route_decision(zip_sha256: str, manifest_variant: str) -> str:
    """Return v0, reject, or legacy; a partial allowlist match must never fall through."""
    sha_matches = zip_sha256 == NESTED_FRONTIER_SHA256
    variant_matches = manifest_variant == FRONTIER_DEPLOYMENT_VARIANT
    if sha_matches and variant_matches:
        return "v0"
    if sha_matches or variant_matches:
        return "reject"
    return "legacy"


def collect_rows(audio_dir: str | Path, label_dir: str | Path, limit: int | None = None):
    """Build inference rows from permitted timing spans only; speaker/text never leave loader."""
    from src.loaders import load_m2_feature_spans

    audio_root, label_root = Path(audio_dir), Path(label_dir)
    wavs = sorted(audio_root.glob("*.wav"), key=lambda path: path.name.encode("utf-8"))
    labels = sorted(label_root.glob("*.json"), key=lambda path: path.name.encode("utf-8"))
    wav_by_id = {path.stem: path for path in wavs}
    label_by_id = {path.stem: path for path in labels}
    if len(wav_by_id) != len(wavs) or len(label_by_id) != len(labels) or set(wav_by_id) != set(label_by_id):
        raise ValueError("audio/label filenames must be unique and paired")
    rows = []
    keys = []
    for call_id in sorted(wav_by_id, key=lambda value: value.encode("utf-8")):
        for span in load_m2_feature_spans(label_by_id[call_id]):
            if span.start_ms < 0 or span.end_ms <= span.start_ms:
                raise ValueError(f"invalid M2 timing span in {call_id}")
            rows.append(frontend.Row(call_id, span.start_ms, span.end_ms, 0))
            keys.append((call_id, span.start_ms, span.end_ms))
            if limit is not None and len(rows) >= limit:
                return rows, keys
    if not rows:
        raise ValueError("no M2 inference rows found")
    return rows, keys


def _validate_probabilities(values: Any, name: str, expected_rows: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or (expected_rows is not None and array.shape != (expected_rows,)):
        raise ValueError(f"{name} must be a one-dimensional probability array")
    if not np.isfinite(array).all() or np.any((array < 0.0) | (array > 1.0)):
        raise ValueError(f"{name} must be finite and in [0,1]")
    return array


def _ensure_new_run_outputs(csv_out: str | Path, npz_out: str | Path, report_out: str | Path) -> None:
    csv_path, npz_path, report_path = map(Path, (csv_out, npz_out, report_out))
    provenance_path = npz_path.with_suffix(".provenance.json")
    required = (csv_path, npz_path, report_path, Path(f"{report_path}.sha256"), provenance_path)
    existing = [str(path) for path in required if path.exists()]
    if existing:
        raise FileExistsError(f"M2 run outputs are write-once; existing={existing}")


def adapt_frontier_output(backend_output: dict[str, Any], *, run_variant: str) -> dict[str, np.ndarray]:
    if run_variant not in {"V0", "V2"}:
        raise ValueError("frontier adapter accepts V0 or V2 only")
    required = {"audio_name", "start_ms", "end_ms", "p_w2v", "p_660hz_rich", "p_ensemble"}
    if set(backend_output) != required:
        raise ValueError("frontier backend output member set mismatch")
    n = len(backend_output["audio_name"])
    names = np.asarray(backend_output["audio_name"])
    starts = np.asarray(backend_output["start_ms"])
    ends = np.asarray(backend_output["end_ms"])
    if names.shape != (n,) or starts.shape != (n,) or ends.shape != (n,):
        raise ValueError("frontier row-key arrays have invalid shapes")
    if starts.dtype != np.int64 or ends.dtype != np.int64:
        raise ValueError("frontier row-key times must be int64")
    p_ensemble = _validate_probabilities(backend_output["p_ensemble"], "p_ensemble", n)
    output = {"p_final" if run_variant == "V0" else "p_ref": p_ensemble.copy()}
    if run_variant == "V0":
        output["p_w2v"] = _validate_probabilities(backend_output["p_w2v"], "p_w2v", n)
        output["p_660hz_rich"] = _validate_probabilities(backend_output["p_660hz_rich"], "p_660hz_rich", n)
    return output


def invoke_frontier_backend(
    *, frontier_zip_path: str | Path, audio_dir: str | Path, label_dir: str | Path,
    work_dir: str | Path, allowlist: dict[str, Any], allowlist_sha256: str,
    max_segments: int | None = None,
) -> dict[str, np.ndarray]:
    """Call the pinned existing CUDA backend with one shared V0/V2 runtime record."""
    validate_frontier_allowlist(allowlist)
    if max_segments is not None and (type(max_segments) is not int or max_segments < 1):
        raise ValueError("max_segments must be a positive integer or None")
    path = Path(frontier_zip_path)
    if sha256_file(path) != allowlist["zip_sha256"]:
        raise ValueError("frontier ZIP SHA differs from V0 allowlist")
    if sha256_file(FRONTIER_BACKEND) != allowlist["backend_sha256"]:
        raise ValueError("frontier backend source SHA differs from V0 allowlist")
    if sha256_file(Path(__file__)) != allowlist["adapter_sha256"]:
        raise ValueError("frontier adapter source SHA differs from V0 allowlist")
    if sha256_file(INFERENCE_ENTRYPOINT) != allowlist["dispatcher_sha256"]:
        raise ValueError("inference dispatcher SHA differs from V0 allowlist")
    if FRONTIER_RUNTIME_SETTINGS != allowlist["runtime_settings"]:
        raise ValueError("frontier runtime settings differ from V0 allowlist")
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    output_csv, output_npz = root / "frontier.csv", root / "frontier.npz"
    status, terminal = root / "frontier.status.json", root / "frontier.terminal.json"
    run_log, pid = root / "frontier.run.log", root / "frontier.pid"
    if any(path.exists() for path in (output_csv, output_npz, status, terminal, run_log, pid)):
        raise FileExistsError("frontier work paths must be new")
    from . import m2_w2v_660hz_ensemble_inference as backend

    args = argparse.Namespace(
        audio_dir=Path(audio_dir), label_dir=Path(label_dir), ckpt_path=path,
        output=output_csv, probabilities_out=output_npz, device="cuda", batch_size=16,
        threads=2, max_segments=None, status_out=status, terminal_status_out=terminal,
        run_log=run_log, pid_out=pid,
    )
    args.max_segments = max_segments
    backend.run(args)
    with np.load(output_npz, allow_pickle=False) as archive:
        expected = {"audio_name", "start_ms", "end_ms", "p_w2v", "p_660hz_rich", "p_ensemble"}
        if set(archive.files) != expected:
            raise ValueError("frontier backend NPZ member set mismatch")
        return {name: np.asarray(archive[name]) for name in archive.files}


def run_whisper_single(
    payload: Any, *, run_variant: str, audio_dir: str | Path, label_dir: str | Path,
    batch_size: int = DEPLOYMENT_BATCH_SIZE, device: str = "cpu", threads: int = 1,
    limit: int | None = None,
    row_data: tuple[Sequence[Any], Sequence[tuple[str, int, int]]] | None = None,
    progress: DeploymentProgress | None = None,
) -> dict[str, Any]:
    """Run one verified V1 payload over timing-only rows in stable input order."""
    import torch

    if run_variant not in {"V1-A", "V1-B"} or batch_size != DEPLOYMENT_BATCH_SIZE:
        raise ValueError("invalid Whisper variant or deployment batch size")
    if threads < 1:
        raise ValueError("threads must be positive")
    window = "A" if run_variant == "V1-A" else "B"
    rows, keys = collect_rows(audio_dir, label_dir, limit) if row_data is None else row_data
    rows, keys = list(rows), list(keys)
    if limit is not None:
        rows, keys = rows[:limit], keys[:limit]
    if len(rows) != len(keys) or not rows:
        raise ValueError("Whisper inference rows and row keys must be non-empty and aligned")
    torch.set_num_threads(threads)
    payload = payload.to(device).eval()
    dataset = frontend.AudioFeatureDataset(
        rows, Path(audio_dir), payload.whisper_feature_extractor, window, include_targets=False
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=frontend.collate_feature_rows,
    )
    if progress is not None:
        progress.phase_start(f"forward_{run_variant}", len(loader))
    probabilities = []
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            batch = frontend._move_batch(batch, device)
            logits = frontend.forward_feature_rows(payload, batch, window).float()
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().astype(np.float64).tolist())
            if progress is not None:
                progress.step(batch_index)
    p = _validate_probabilities(probabilities, run_variant, len(keys))
    member = "p_A" if run_variant == "V1-A" else "p_B"
    return {"row_keys": keys, member: p, "p_final": p.copy()}


def run_whisper_medium(
    payload: Any, *, audio_dir: str | Path, label_dir: str | Path,
    batch_size: int = DEPLOYMENT_BATCH_SIZE, device: str = "cpu", threads: int = 1,
    limit: int | None = None,
    row_data: tuple[Sequence[Any], Sequence[tuple[str, int, int]]] | None = None,
    progress: DeploymentProgress | None = None,
) -> dict[str, Any]:
    """Run the schema-14 medium payload through the shared window-B path."""
    import torch

    if batch_size != DEPLOYMENT_BATCH_SIZE or threads < 1:
        raise ValueError("invalid Whisper-medium deployment batch/thread count")
    if getattr(payload, "_m2_whisper_identity", None) != "medium":
        raise ValueError("schema-14 medium inference requires a medium payload")
    rows, keys = collect_rows(audio_dir, label_dir, limit) if row_data is None else row_data
    rows, keys = list(rows), list(keys)
    if limit is not None:
        rows, keys = rows[:limit], keys[:limit]
    if len(rows) != len(keys) or not rows:
        raise ValueError("Whisper-medium rows and row keys must be non-empty and aligned")
    torch.set_num_threads(threads)
    payload = payload.to(device).eval()
    dataset = frontend.AudioFeatureDataset(
        rows, Path(audio_dir), payload.whisper_feature_extractor, "B", include_targets=False,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=frontend.collate_feature_rows,
    )
    if progress is not None:
        progress.phase_start("forward_V3M_medium", len(loader))
    probabilities = []
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            batch = frontend._move_batch(batch, device)
            logits = frontend.forward_feature_rows(payload, batch, "B").float()
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().astype(np.float64).tolist())
            if progress is not None:
                progress.step(batch_index)
    p = _validate_probabilities(probabilities, "p_M", len(keys))
    return {"row_keys": keys, "p_M": p}


def blend_v2(p_ref: Any, p_a: Any, p_b: Any, *, w: float, source: str) -> np.ndarray:
    ref = _validate_probabilities(p_ref, "p_ref")
    a = _validate_probabilities(p_a, "p_A", len(ref))
    b = _validate_probabilities(p_b, "p_B", len(ref))
    if source not in {"p_A", "p_B", "p_M"} or not 0.05 <= float(w) <= 1.0:
        raise ValueError("invalid V2 blend source or weight")
    p_w = a if source == "p_A" else b if source == "p_B" else 0.5 * a + 0.5 * b
    return _validate_probabilities((1.0 - float(w)) * ref + float(w) * p_w, "p_final", len(ref))


def blend_v3m(p_ref: Any, p_a: Any, p_b: Any, p_m: Any) -> np.ndarray:
    """Replay the frozen V3M float64 blend in one shared operation order."""
    ref = _validate_probabilities(p_ref, "p_ref")
    a = _validate_probabilities(p_a, "p_A", len(ref))
    b = _validate_probabilities(p_b, "p_B", len(ref))
    medium = _validate_probabilities(p_m, "p_M", len(ref))
    return _validate_probabilities(
        0.63 * ref + 0.37 * ((a + b + medium) / 3.0), "p_final", len(ref),
    )


def blend_v3m_no_b(p_ref: Any, p_a: Any, p_m: Any) -> np.ndarray:
    """Fixed V3M ablation: preserve the 0.37 Whisper share across A and M."""
    ref = _validate_probabilities(p_ref, "p_ref")
    a = _validate_probabilities(p_a, "p_A", len(ref))
    medium = _validate_probabilities(p_m, "p_M", len(ref))
    return _validate_probabilities(
        0.63 * ref + 0.37 * ((a + medium) / 2.0), "p_final", len(ref),
    )


def blend_v3m_medium_only(p_ref: Any, p_m: Any) -> np.ndarray:
    """Fixed V3M variant: the whole 0.37 Whisper share goes to Whisper-medium."""
    ref = _validate_probabilities(p_ref, "p_ref")
    medium = _validate_probabilities(p_m, "p_M", len(ref))
    return _validate_probabilities(0.63 * ref + 0.37 * medium, "p_final", len(ref))


def _arrays_for_variant(run_variant: str, arrays: dict[str, Any]) -> dict[str, np.ndarray]:
    expected = set(VARIANT_NPZ_MEMBERS[run_variant])
    if set(arrays) != expected - {"audio_name", "start_ms", "end_ms"}:
        raise ValueError(f"{run_variant} probability member set mismatch")
    if "p_final" not in arrays:
        raise ValueError("p_final is required")
    n = len(np.asarray(arrays["p_final"]))
    return {name: _validate_probabilities(value, name, n) for name, value in arrays.items()}


def write_run_artifacts(
    *, row_keys: Sequence[tuple[str, int, int]], arrays: dict[str, Any], run_variant: str,
    threshold: float, csv_out: str | Path, npz_out: str | Path,
    report_out: str | Path, provenance: dict[str, Any],
) -> dict[str, Any]:
    if run_variant not in VARIANT_NPZ_MEMBERS or type(threshold) is not float or threshold != FIXED_DECISION_THRESHOLD:
        raise ValueError("unknown run variant or non-fixed threshold")
    csv_path, npz_path, report_path = map(Path, (csv_out, npz_out, report_out))
    provenance_path = npz_path.with_suffix(".provenance.json")
    paths = (csv_path, npz_path, report_path, Path(f"{report_path}.sha256"), provenance_path)
    if any(path.exists() for path in paths):
        raise FileExistsError("M2 run outputs are write-once")
    prob = _arrays_for_variant(run_variant, arrays)
    n = len(row_keys)
    if n == 0 or any(len(value) != n for value in prob.values()):
        raise ValueError("row keys/probability arrays are empty or misaligned")
    if len(set(row_keys)) != n:
        raise ValueError("duplicate output row key")
    if run_variant == "V1-A" and not np.array_equal(prob["p_final"], prob["p_A"]):
        raise ValueError("V1-A p_final must bitwise equal p_A")
    if run_variant == "V1-B" and not np.array_equal(prob["p_final"], prob["p_B"]):
        raise ValueError("V1-B p_final must bitwise equal p_B")
    if run_variant == "V2":
        replay = blend_v2(
            prob["p_ref"], prob["p_A"], prob["p_B"],
            w=float(provenance["blend_w"]), source=str(provenance["blend_source"]),
        )
        if not np.array_equal(prob["p_final"], replay):
            raise ValueError("V2 p_final fails the fixed float64 blend replay")
    if run_variant == "V3M":
        replay = 0.63 * prob["p_ref"] + 0.37 * (
            (prob["p_A"] + prob["p_B"] + prob["p_M"]) / 3.0
        )
        if not np.array_equal(prob["p_final"], replay):
            raise ValueError("V3M p_final fails the fixed float64 blend replay")
    if run_variant == "V3M-NOB":
        replay = 0.63 * prob["p_ref"] + 0.37 * (
            (prob["p_A"] + prob["p_M"]) / 2.0
        )
        if not np.array_equal(prob["p_final"], replay):
            raise ValueError("V3M-NOB p_final fails the fixed float64 no-B replay")
    if run_variant == "V3M-M":
        replay = 0.63 * prob["p_ref"] + 0.37 * prob["p_M"]
        if not np.array_equal(prob["p_final"], replay):
            raise ValueError("V3M-M p_final fails the fixed float64 medium-only replay")
    names = np.asarray([f"{key[0]}.wav" for key in row_keys], dtype="U")
    call_order = [key[0] for key in row_keys]
    unique_calls = list(dict.fromkeys(call_order))
    if unique_calls != sorted(unique_calls, key=lambda value: value.encode("utf-8")):
        raise ValueError("output call order is not sorted")
    starts = np.asarray([key[1] for key in row_keys], dtype=np.int64)
    ends = np.asarray([key[2] for key in row_keys], dtype=np.int64)
    output_arrays = {"audio_name": names, "start_ms": starts, "end_ms": ends, **prob}
    if set(output_arrays) != set(VARIANT_NPZ_MEMBERS[run_variant]):
        raise ValueError("NPZ output member set differs from the variant contract")
    checkpoint_weights = {
        "V0": {"p_final_source": "p_ensemble"},
        "V1-A": {"p_A": 1.0},
        "V1-B": {"p_B": 1.0},
    }
    if run_variant == "V2":
        checkpoint_weights["V2"] = {
            "p_ref": 1.0 - float(provenance["blend_w"]),
            "p_W": float(provenance["blend_w"]),
            "p_W_source": str(provenance["blend_source"]),
        }
    if run_variant == "V3M":
        checkpoint_weights["V3M"] = {
            "p_ref": 0.63, "p_A": 0.37 / 3.0,
            "p_B": 0.37 / 3.0, "p_M": 0.37 / 3.0,
            "formula": "0.63*p_ref+0.37*((p_A+p_B+p_M)/3.0)",
        }
    if run_variant == "V3M-NOB":
        checkpoint_weights["V3M-NOB"] = {
            "p_ref": 0.63, "p_A": 0.37 / 2.0,
            "p_B": 0.0, "p_M": 0.37 / 2.0,
            "formula": "0.63*p_ref+0.37*((p_A+p_M)/2.0)",
        }
    if run_variant == "V3M-M":
        checkpoint_weights["V3M-M"] = {
            "p_ref": 0.63, "p_A": 0.0, "p_B": 0.0, "p_M": 0.37,
            "formula": "0.63*p_ref+0.37*p_M",
        }
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["audio file name", "startAt", "endAt", "speaker"])
        labels = fixed_decision_label(prob["p_final"])
        writer.writerows((names[i], starts[i], ends[i], int(labels[i])) for i in range(n))
        handle.flush()
        os.fsync(handle.fileno())
    with npz_path.open("xb") as handle:
        np.savez(handle, **output_arrays)
        handle.flush()
        os.fsync(handle.fileno())
    source = dict(provenance)
    source.update({
        "schema_version": 2, "mission": 2, "run_variant": run_variant,
        "metric_class": "deployment_inference", "official_score": False,
        "checkpoint": str(Path(provenance["checkpoint"]).resolve()),
        "checkpoint_sha256": sha256_file(provenance["checkpoint"]),
        "csv": str(csv_path.resolve()), "csv_sha256": sha256_file(csv_path),
        "probabilities": str(npz_path.resolve()), "probabilities_sha256": sha256_file(npz_path),
        "rows": n, "calls": len(unique_calls), "threshold": FIXED_DECISION_THRESHOLD,
        "checkpoint_threshold": FIXED_DECISION_THRESHOLD,
        "checkpoint_weights": checkpoint_weights[run_variant],
        "run_report": str(report_path.resolve()),
        "threshold_rule": "p_final >= 0.5", "npz_members": list(VARIANT_NPZ_MEMBERS[run_variant]),
    })
    _write_once_json(provenance_path, source)
    report = {
        **source, "status": "official_validation_candidate_complete",
        "score_schema_version": 2,
        "metric_class": "official_validation_candidate", "official_score": False,
        "score_contract": "ZIP -> mission2/inference.py -> full Validation CSV/NPZ",
        "deployment_csv": str(csv_path.resolve()), "deployment_csv_sha256": source["csv_sha256"],
        "deployment_probabilities": str(npz_path.resolve()),
        "deployment_probabilities_sha256": source["probabilities_sha256"],
        "deployment_provenance": str(provenance_path.resolve()),
        "deployment_provenance_sha256": sha256_file(provenance_path),
        "alignment": {
            "sorted_unique_calls": True,
            "unique_call_start_end_keys": True,
            "csv_probability_binary_equal": True,
            "mixed_probability_exact_replay": True,
            "variant_replay_rule": {
                "V0": "V0_adapter_copy_not_recomputed",
                "V1-A": "p_final_bitwise_equals_p_A",
                "V1-B": "p_final_bitwise_equals_p_B",
                "V2": "float64_blend_replay",
                "V3M": "float64_fixed_three_member_medium_blend_replay",
                "V3M-NOB": "float64_fixed_no_b_medium_blend_replay",
                "V3M-M": "float64_fixed_medium_only_blend_replay",
            }[run_variant],
        },
    }
    serialized = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    with report_path.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())
    report_sha = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    with Path(f"{report_path}.sha256").open("x", encoding="utf-8") as handle:
        handle.write(f"{report_sha}  {report_path.name}\n")
        handle.flush()
        os.fsync(handle.fileno())
    return {**report, "report_sha256": report_sha}


def load_manifest_from_zip(checkpoint_path: str | Path) -> tuple[dict[str, Any], str]:
    path = Path(checkpoint_path)
    checkpoint_sha = sha256_file(path)
    with zipfile.ZipFile(path, "r") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or any(name.startswith("/") or ".." in Path(name).parts or "\\" in name for name in names):
            raise ValueError("unsafe or duplicate ZIP member names")
        manifest = json.loads(archive.read("manifest.json"))
        if type(manifest) is not dict:
            raise ValueError("deployment ZIP manifest must be an object")
        validate_whisper_manifest_contract(manifest, names)
        for info in archive.infolist():
            if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
                raise ValueError("deployment ZIP members must be stored and unencrypted")
        members = manifest["members"]
        for name, expected in members.items():
            digest = hashlib.sha256()
            with archive.open(name) as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"deployment member SHA mismatch: {name}")
        if manifest["schema_version"] in {12, 14}:
            with archive.open(NESTED_FRONTIER_MEMBER) as handle:
                digest = hashlib.sha256()
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != NESTED_FRONTIER_SHA256:
                raise ValueError("nested frontier ZIP SHA mismatch")
        if manifest["schema_version"] == 14:
            from .m2_whisper_contract import validate_medium_blend_manifest

            validate_medium_blend_manifest(
                manifest, names,
                member_bytes={
                    WHISPER_MEDIUM_BLEND_SPEC_MEMBER:
                    archive.read(WHISPER_MEDIUM_BLEND_SPEC_MEMBER),
                },
            )
    return manifest, checkpoint_sha


def infer_v1_or_v2(
    *, checkpoint_path: str | Path, audio_dir: str | Path, label_dir: str | Path,
    csv_out: str | Path, npz_out: str | Path, report_out: str | Path,
    variant_manifest_path: str | Path | None, frontier_allowlist_path: str | Path | None,
    device: str, threads: int = 2,
    expected_snapshot_files: dict[str, str] | None = None,
    progress: DeploymentProgress | None = None,
) -> dict[str, Any]:
    _ensure_new_run_outputs(csv_out, npz_out, report_out)
    manifest, checkpoint_sha = load_manifest_from_zip(checkpoint_path)
    schema = manifest["schema_version"]
    if schema == 11:
        run_variant = manifest["run_variant"]
    elif schema == 12:
        run_variant = "V2"
    elif schema == 14:
        run_variant = manifest["run_variant"]
    else:
        raise ValueError("Whisper deployment accepts schema 11, 12, or M2 schema 14")
    if variant_manifest_path is None:
        raise ValueError("--variant_manifest is required for V1/V2 deployment")
    variant_manifest, variant_sha = read_verified_contract(variant_manifest_path)
    validate_variant_manifest(variant_manifest, run_variant)
    if schema in {12, 14} and frontier_allowlist_path is None:
        raise ValueError("--frontier_allowlist is required for V2/V3M deployment")
    if schema in {12, 14}:
        allowlist, allowlist_sha = read_verified_contract(frontier_allowlist_path)
        validate_frontier_allowlist(allowlist)
        if (allowlist["backend_sha256"] != sha256_file(FRONTIER_BACKEND)
                or allowlist["adapter_sha256"] != sha256_file(Path(__file__))
                or allowlist["dispatcher_sha256"] != sha256_file(INFERENCE_ENTRYPOINT)
                or allowlist["runtime_settings"] != FRONTIER_RUNTIME_SETTINGS):
            raise ValueError("V2 frontier allowlist does not match current runtime sources/settings")
    else:
        allowlist_sha = None
    snapshot_map = (dict(expected_snapshot_files) if expected_snapshot_files is not None
                    else frontend.load_snapshot_hash_manifest(SNAPSHOT_PROTOCOL)[0])
    windows = ("A", "B") if schema in {12, 14} else ("A" if run_variant == "V1-A" else "B",)
    for window in windows:
        prefix = f"whisper_{window}/"
        for name in ("config.json", "preprocessor_config.json"):
            member = prefix + name
            if manifest["members"].get(member) != snapshot_map.get(name):
                raise ValueError(f"Whisper payload does not match the pinned snapshot reference: {member}")
    if progress is not None:
        progress.phase_start("collect_validation_rows", ROWS)
    rows, row_keys = collect_rows(audio_dir, label_dir)
    if len(rows) != ROWS or len({row.call_id for row in rows}) != CALLS:
        raise ValueError("official M2 inference requires full Validation coverage")
    if progress is not None:
        progress.step(ROWS)
    with tempfile.TemporaryDirectory(prefix="m2_whisper_payload_") as temp_name:
        root = Path(temp_name)
        if progress is not None:
            progress.phase_start("extract_verified_payload", 1)
        with zipfile.ZipFile(checkpoint_path, "r") as archive:
            for name in archive.namelist():
                if name == "manifest.json":
                    continue
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, dest.open("xb") as dst:
                    while block := src.read(1 << 20):
                        dst.write(block)
        if progress is not None:
            progress.step(1)
        if schema == 11:
            window = "A" if run_variant == "V1-A" else "B"
            from .submission_inference_m2_whisper import load_whisper_payload

            payload = load_whisper_payload(root, window, manifest)
            result = run_whisper_single(
                payload, run_variant=run_variant, audio_dir=audio_dir, label_dir=label_dir,
                batch_size=DEPLOYMENT_BATCH_SIZE, device=device, threads=threads,
                row_data=(rows, row_keys),
                progress=progress,
            )
            arrays = {"p_final": result["p_final"], "p_A" if window == "A" else "p_B": result["p_A" if window == "A" else "p_B"]}
            row_keys = result["row_keys"]
            settings = {"device": device, "batch_size": DEPLOYMENT_BATCH_SIZE, "threads": threads}
        else:
            from .submission_inference_m2_whisper import load_whisper_payload

            # The V3M protocol fixes inference order as nested V0/reference,
            # then A, B, and finally M. Preserve V2's historical A/B/reference
            # order byte-for-byte and apply the ordering change only to schema 14.
            p_ref = None
            if schema == 14:
                if progress is not None:
                    progress.phase_start("frontier_reference", 1)
                p_ref = _run_nested_frontier(
                    root / NESTED_FRONTIER_MEMBER, audio_dir, label_dir, frontier_allowlist_path,
                    root / "frontier_work", expected_row_keys=row_keys,
                )
                if progress is not None:
                    progress.step(1)
            payload_a = load_whisper_payload(root, "A", manifest)
            payload_b = load_whisper_payload(root, "B", manifest)
            result_a = run_whisper_single(payload_a, run_variant="V1-A", audio_dir=audio_dir,
                                          label_dir=label_dir, device=device, threads=threads,
                                          row_data=(rows, row_keys), progress=progress)
            result_b = run_whisper_single(payload_b, run_variant="V1-B", audio_dir=audio_dir,
                                          label_dir=label_dir, device=device, threads=threads,
                                          row_data=(rows, row_keys), progress=progress)
            if result_a["row_keys"] != result_b["row_keys"] or result_a["row_keys"] != row_keys:
                raise ValueError("V2 A/B row-key order differs")
            if schema == 12:
                if progress is not None:
                    progress.phase_start("frontier_reference", 1)
                p_ref = _run_nested_frontier(
                    root / NESTED_FRONTIER_MEMBER, audio_dir, label_dir, frontier_allowlist_path,
                    root / "frontier_work", expected_row_keys=row_keys,
                )
                if progress is not None:
                    progress.step(1)
                spec = _read_json(root / manifest["blend_spec_member"])
                p_final = blend_v2(
                    p_ref, result_a["p_A"], result_b["p_B"],
                    w=float(spec["blend_w"]), source=spec["blend_source"],
                )
                arrays = {"p_final": p_final, "p_ref": p_ref,
                          "p_A": result_a["p_A"], "p_B": result_b["p_B"]}
            else:
                if p_ref is None:
                    raise RuntimeError("schema-14 frontier reference must run before A/B")
                payload_m = load_whisper_payload(root, "M", manifest)
                result_m = run_whisper_medium(
                    payload_m, audio_dir=audio_dir, label_dir=label_dir,
                    batch_size=DEPLOYMENT_BATCH_SIZE, device=device, threads=threads,
                    row_data=(rows, row_keys), progress=progress,
                )
                if result_m["row_keys"] != row_keys:
                    raise ValueError("V3M medium row-key order differs")
                p_m = result_m["p_M"]
                if run_variant == "V3M":
                    p_final = blend_v3m(p_ref, result_a["p_A"], result_b["p_B"], p_m)
                elif run_variant == "V3M-NOB":
                    p_final = blend_v3m_no_b(p_ref, result_a["p_A"], p_m)
                elif run_variant == "V3M-M":
                    p_final = blend_v3m_medium_only(p_ref, p_m)
                else:
                    raise ValueError("unknown schema-14 run variant")
                arrays = {"p_final": p_final, "p_ref": p_ref,
                          "p_A": result_a["p_A"], "p_B": result_b["p_B"], "p_M": p_m}
            settings = {"device": device, "batch_size": DEPLOYMENT_BATCH_SIZE, "threads": threads,
                        "frontier_runtime_settings": FRONTIER_RUNTIME_SETTINGS,
                        "frontier_allowlist_sha256": allowlist_sha,
                        "nested_frontier_member": NESTED_FRONTIER_MEMBER,
                        "nested_frontier_sha256": NESTED_FRONTIER_SHA256,
                        "nested_frontier_tempfile_sha256": sha256_file(root / NESTED_FRONTIER_MEMBER),
                        "frontier_manifest_sha256": _zip_member_sha256(root / NESTED_FRONTIER_MEMBER, "manifest.json"),
                        "p_ref_source": "p_ensemble"}
            if schema == 12:
                settings.update({
                    "blend_w": float(spec["blend_w"]),
                    "blend_source": str(spec["blend_source"]),
                })
            else:
                settings.update({
                    "medium_model_source": manifest["medium_model_source"],
                    "medium_model_revision": manifest["medium_model_revision"],
                    "medium_model_sha256": manifest["medium_model_sha256"],
                    "medium_model_bytes": manifest["medium_model_bytes"],
                    "medium_epoch": manifest["medium_epoch"],
                    "medium_window": manifest["medium_window"],
                    "medium_training_source": manifest["medium_training_source"],
                    "blend_formula": manifest["blend_formula"],
                    "incumbent_v2_zip_sha256": manifest["incumbent_v2_zip_sha256"],
                })
        provenance = _base_provenance(
            checkpoint_path=checkpoint_path, checkpoint_sha=checkpoint_sha,
            run_variant=run_variant, variant_manifest_path=variant_manifest_path,
            variant_manifest_sha=variant_sha, audio_dir=audio_dir, label_dir=label_dir,
            device=device, threads=threads, extra=settings,
        )
        if progress is not None:
            progress.phase_start("write_run_artifacts", 1)
        result = write_run_artifacts(
            row_keys=row_keys, arrays=arrays, run_variant=run_variant,
            threshold=FIXED_DECISION_THRESHOLD, csv_out=csv_out, npz_out=npz_out,
            report_out=report_out, provenance=provenance,
        )
        if progress is not None:
            progress.step(1)
        return result


def _run_nested_frontier(
    frontier_zip: Path, audio_dir: str | Path, label_dir: str | Path,
    allowlist_path: str | Path | None, work_dir: Path,
    expected_row_keys: Sequence[tuple[str, int, int]],
) -> np.ndarray:
    if allowlist_path is None:
        raise ValueError("--frontier_allowlist is required for V2")
    allowlist, allowlist_sha = read_verified_contract(allowlist_path)
    validate_frontier_allowlist(allowlist)
    if sha256_file(frontier_zip) != allowlist["zip_sha256"]:
        raise ValueError("nested frontier ZIP differs from allowlist")
    with zipfile.ZipFile(frontier_zip, "r") as archive:
        nested_manifest = _read_json_bytes(archive.read("manifest.json"))
    if nested_manifest.get("deployment_variant") != FRONTIER_DEPLOYMENT_VARIANT:
        raise ValueError("nested frontier variant differs from the pinned duration-gate variant")
    outputs = invoke_frontier_backend(
        frontier_zip_path=frontier_zip, audio_dir=audio_dir, label_dir=label_dir,
        work_dir=work_dir, allowlist=allowlist, allowlist_sha256=allowlist_sha,
    )
    observed = _backend_row_keys(outputs)
    if observed != list(expected_row_keys):
        raise ValueError("nested frontier row-key order differs from Whisper row order")
    return adapt_frontier_output(outputs, run_variant="V2")["p_ref"]


def _backend_row_keys(output: dict[str, Any]) -> list[tuple[str, int, int]]:
    names = [value.decode() if isinstance(value, bytes) else str(value) for value in output["audio_name"]]
    return [(name[:-4] if name.lower().endswith(".wav") else name, int(start), int(end))
            for name, start, end in zip(names, output["start_ms"], output["end_ms"], strict=True)]


def _read_json_bytes(payload: bytes) -> dict[str, Any]:
    value = json.loads(payload.decode("utf-8"))
    if type(value) is not dict:
        raise ValueError("ZIP JSON member must be an object")
    return value


def _base_provenance(
    *, checkpoint_path: str | Path, checkpoint_sha: str, run_variant: str,
    variant_manifest_path: str | Path | None, variant_manifest_sha: str,
    audio_dir: str | Path, label_dir: str | Path, device: str, threads: int,
    extra: dict[str, Any],
) -> dict[str, Any]:
    from . import m2_whisper_contract as contract
    import torch
    import transformers

    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("official M2 CUDA provenance requires exactly one visible GPU")
        device_name = torch.cuda.get_device_name(0)
        if "A100" not in device_name.upper():
            raise RuntimeError(f"official M2 Validation scoring requires A100, got {device_name}")
        visible_device_count = torch.cuda.device_count()
        cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    else:
        device_name = None
        visible_device_count = 0
        cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")

    input_files = []
    for directory, suffix in ((Path(audio_dir), ".wav"), (Path(label_dir), ".json")):
        for path in sorted(directory.glob(f"*{suffix}"), key=lambda value: value.name.encode("utf-8")):
            identity = sha256_file(path) if suffix == ".json" else str(path.stat().st_size)
            input_files.append((directory.name, path.name, identity))
    input_manifest_sha = hashlib.sha256(json.dumps(input_files, separators=(",", ":")).encode()).hexdigest()
    provenance = {
        "mission": 2, "producer": "mission2/inference.py -> src.m2_whisper_deployment",
        "metric_class": "deployment_inference", "official_score": False,
        "score_contract": "ZIP -> mission2/inference.py -> full Validation CSV/NPZ",
        "checkpoint": str(Path(checkpoint_path).resolve()), "checkpoint_sha256": checkpoint_sha,
        "run_variant": run_variant, "variant_manifest": str(Path(variant_manifest_path).resolve()) if variant_manifest_path else None,
        "variant_manifest_sha256": variant_manifest_sha,
        "inference_entrypoint": str(INFERENCE_ENTRYPOINT.resolve()),
        "entrypoint_sha256": sha256_file(INFERENCE_ENTRYPOINT),
        "inference_entrypoint_sha256": sha256_file(INFERENCE_ENTRYPOINT),
        "submission_inference": str(SUBMISSION_INFERENCE.resolve()),
        "submission_inference_sha256": sha256_file(SUBMISSION_INFERENCE),
        "deployment_adapter": str(Path(__file__).resolve()),
        "deployment_adapter_sha256": sha256_file(Path(__file__)),
        "backend_sha256": sha256_file(FRONTIER_BACKEND) if run_variant in {"V0", "V2", "V3M", "V3M-NOB", "V3M-M"} else None,
        "frontend_sha256": sha256_file(FRONTEND_SOURCE),
        "snapshot_reference_protocol_sha256": frontend.M1_WHISPER_PROTOCOL_SHA256,
        "input_manifest_sha256": input_manifest_sha,
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "scoring_runtime": contract.SCORING_RUNTIME,
        "device": device, "batch_size": DEPLOYMENT_BATCH_SIZE, "threads": threads,
        "device_name": device_name, "visible_device_count": visible_device_count,
        "cuda_visible_devices": cuda_visible_devices,
        "applied_threshold": FIXED_DECISION_THRESHOLD, "threshold_rule": "p_final >= 0.5",
        "npz_members": list(VARIANT_NPZ_MEMBERS[run_variant]), **extra,
    }
    return provenance


def _zip_member_sha256(zip_path: str | Path, member: str) -> str:
    digest = hashlib.sha256()
    with zipfile.ZipFile(zip_path, "r") as archive, archive.open(member) as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_v0(
    *, frontier_zip_path: str | Path, audio_dir: str | Path, label_dir: str | Path,
    csv_out: str | Path, npz_out: str | Path, report_out: str | Path,
    frontier_allowlist_path: str | Path,
    progress: DeploymentProgress | None = None,
) -> dict[str, Any]:
    _ensure_new_run_outputs(csv_out, npz_out, report_out)
    allowlist, allowlist_sha = read_verified_contract(frontier_allowlist_path)
    validate_frontier_allowlist(allowlist)
    if sha256_file(frontier_zip_path) != NESTED_FRONTIER_SHA256:
        raise ValueError("V0 frontier ZIP SHA mismatch")
    with tempfile.TemporaryDirectory(prefix="m2_frontier_v0_") as temp_name:
        if progress is not None:
            progress.phase_start("frontier_backend", ROWS)
        backend_output = invoke_frontier_backend(
            frontier_zip_path=frontier_zip_path, audio_dir=audio_dir, label_dir=label_dir,
            work_dir=temp_name, allowlist=allowlist, allowlist_sha256=allowlist_sha,
        )
        if progress is not None:
            progress.step(ROWS)
        row_keys = _backend_row_keys(backend_output)
        rows, expected_keys = collect_rows(audio_dir, label_dir)
        if row_keys != expected_keys or len(rows) != ROWS or len({row.call_id for row in rows}) != CALLS:
            raise ValueError("V0 frontier row keys do not cover Validation in canonical order")
        arrays = adapt_frontier_output(backend_output, run_variant="V0")
        provenance = _base_provenance(
            checkpoint_path=frontier_zip_path, checkpoint_sha=sha256_file(frontier_zip_path),
            run_variant="V0", variant_manifest_path=frontier_allowlist_path,
            variant_manifest_sha=allowlist_sha, audio_dir=audio_dir, label_dir=label_dir,
            device=FRONTIER_RUNTIME_SETTINGS["device"], threads=FRONTIER_RUNTIME_SETTINGS["threads"],
            extra={"frontier_allowlist": str(Path(frontier_allowlist_path).resolve()),
                   "frontier_allowlist_sha256": allowlist_sha,
                   "frontier_manifest_sha256": _zip_member_sha256(frontier_zip_path, "manifest.json"),
                   "frontier_runtime_settings": FRONTIER_RUNTIME_SETTINGS,
                   "p_final_source": "p_ensemble"},
        )
        if progress is not None:
            progress.phase_start("write_run_artifacts", 1)
        result = write_run_artifacts(
            row_keys=row_keys, arrays=arrays, run_variant="V0",
            threshold=FIXED_DECISION_THRESHOLD, csv_out=csv_out, npz_out=npz_out,
            report_out=report_out, provenance=provenance,
        )
        if progress is not None:
            progress.step(1)
        return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write_contracts", type=Path)
    args = parser.parse_args(argv)
    if args.write_contracts is not None:
        result = write_contract_files(args.write_contracts)
        print(json.dumps(result, indent=2))
        return 0
    parser.error("deployment execution is dispatched by mission2/inference.py")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
