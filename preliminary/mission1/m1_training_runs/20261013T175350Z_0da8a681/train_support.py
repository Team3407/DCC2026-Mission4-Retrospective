"""Execute the original three training recipes and persist real notebook outputs.

No model recipe or sealed source is modified. Fresh resource checks precede
every GPU stage; the runner observes only its exact child PID.
"""
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import hashlib
import errno
import json
import os
import queue
import shutil
import subprocess
import threading
import time
import traceback
import wave
import sys
import importlib
import random

THREADS = 8
BRANCHES = ("wavlm", "mask_drop", "titanet_benchmark", "titanet")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, value, once=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if once and path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def command(args):
    return subprocess.check_output(args, text=True, timeout=30).strip()


def resources():
    gpu = list(csv.reader(command(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free",
                                  "--format=csv,noheader,nounits"]).splitlines()))
    apps = list(csv.reader(command(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                   "--format=csv,noheader,nounits"]).splitlines()))
    memory = dict((k.rstrip(":"), int(v.split()[0]) * 1024)
                  for k, v in (line.split(None, 1) for line in Path("/proc/meminfo").read_text().splitlines()))
    active = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            args = (path / "cmdline").read_bytes().decode().split("\0")
            if not args or "python" not in Path(args[0]).name:
                continue
            cwd = (path / "cwd").resolve()
            # Only actual known DCC training/inference workers count, not notebook kernels/controllers.
            in_dcc = str(cwd).startswith(os.environ.get("M1_RUNS_ROOT", "/nonexistent")) or any(a.startswith(os.environ.get("M1_RUNS_ROOT", "/nonexistent")) for a in args)
            module = args[args.index("-m") + 1] if "-m" in args else ""
            scripts = [Path(a).name for a in args[1:] if a.endswith(".py")]
            is_worker = module.startswith("src.m1_") or module.startswith("src.m2_") or any(
                name == "inference.py" or "finetune" in name or "extract" in name or "_fit" in name
                or "training" in name or name.startswith("train_") for name in scripts)
            if Path(__file__).name in scripts:
                is_worker = "worker" in args
            if in_dcc and is_worker:
                active.append({"pid": int(path.name), "argv": args[:8]})
        except (OSError, UnicodeError, ValueError, IndexError):
            continue
    return {"observed_at_utc": now(), "gpu": [[v.strip() for v in row] for row in gpu],
            "compute_apps": [[v.strip() for v in row] for row in apps],
            "host_available_bytes": memory["MemAvailable"], "load_average": list(os.getloadavg()),
            "cpu_cores": os.cpu_count(), "active_workers": active}


def choose_gpu(snapshot, min_free_mib=12000):
    if snapshot["host_available_bytes"] < 16 * 1024**3 or len(snapshot["active_workers"]) >= 3:
        return None
    occupied = {row[0] for row in snapshot["compute_apps"] if row}
    for index, uuid, name, total, used, free in snapshot["gpu"]:
        if uuid not in occupied and float(free) >= min_free_mib:
            return uuid
    return None


def status(root, phase, completed, total, started, **fields):
    value = {"schema_version": 1, "status": "running", "phase": phase, "completed": completed,
             "total": total, "elapsed_seconds": time.monotonic() - started,
             "updated_at_utc": now(), "pid": os.getpid(), "throughput": None, "eta_seconds": None, **fields}
    atomic(root / "tmp" / (phase + ".live.json"), value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def prepare(root, *, audio_dir, label_dir, hf_model_dir, titan_model_path):
    root = Path(root).resolve()
    started = time.monotonic()
    split = json.loads((root / "training/split_manifest.json").read_text())
    ids = sorted(split["train"] + split["valid"])
    assert len(ids) == len(set(ids)) == 29200
    assert sha(root / "training/split_manifest.json") == "4d22abc7ba651daf4a911c2bc93df3f4ba832dcc6f8f74835bee2374782044d0"
    audio = Path(audio_dir)
    labels = Path(label_dir)
    hf_original = Path(hf_model_dir)
    initial_titan = Path(titan_model_path)
    for path in (audio, labels, hf_original / "refs/main", initial_titan):
        if not path.exists():
            raise FileNotFoundError(f"준비 입력 없음: {path}. 노트북 경로 설정을 수정하세요.")
    if (root / "inputs").exists() or (root / "input_closure.json").exists():
        raise FileExistsError("이미 준비한 출력 경로입니다. 새 폴더를 사용하세요.")
    revision = (hf_original / "refs/main").read_text().strip()
    for name in ("config.json", "preprocessor_config.json", "pytorch_model.bin"):
        if not (hf_original / "snapshots" / revision / name).is_file():
            raise FileNotFoundError(f"공개 초기 WavLM 캐시 파일 없음: {name}")
    if initial_titan.stat().st_size == 0:
        raise ValueError("초기 TitaNet checkpoint가 비어 있습니다")
    assert {p.stem for p in audio.glob("*.wav")} == set(ids)
    assert {p.stem for p in labels.glob("*.json")} == set(ids)
    copied_audio = root / "inputs/Training/audio"
    copied_labels = root / "inputs/Training/label"
    copied_audio.mkdir(parents=True, exist_ok=False)
    copied_labels.mkdir(parents=True, exist_ok=False)
    def copy_call(call):
        # Hard links keep the stage closed without duplicating 29,200 immutable recordings.
        rows = []
        for source, dest in [(audio / (call + ".wav"), copied_audio / (call + ".wav")),
                             (labels / (call + ".json"), copied_labels / (call + ".json"))]:
            try:
                os.link(source, dest)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copyfile(source, dest)
            rows.append({"path": str(dest.relative_to(root)), "sha256": sha(dest),
                         "bytes": dest.stat().st_size, "mtime_ns": dest.stat().st_mtime_ns})
        with wave.open(str(copied_audio / (call + ".wav"))) as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 8000)
            frames = wav.getnframes()
        label = json.loads((copied_labels / (call + ".json")).read_text())
        assert label["gender"] in ("M", "F")
        spans = [(u["startAt"], u["endAt"]) for u in label["utterances"] if u["speaker"] == 1]
        assert spans and sum(max(0, min(frames, int(e * 8)) - max(0, int(s * 8))) for s, e in spans) >= 2000
        return rows
    manifests = []
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        for i, rows in enumerate(pool.map(copy_call, ids), 1):
            manifests.extend(rows)
            if i == 1 or i % 500 == 0 or i == len(ids):
                status(root, "prepare", i, len(ids), started, resource=resources())
    hf_target = root / "inputs/hf/hub/models--microsoft--wavlm-base-plus-sv"
    (hf_target / "refs").mkdir(parents=True)
    (hf_target / "refs/main").write_text(revision)
    snapshot = hf_target / "snapshots" / revision
    snapshot.mkdir(parents=True)
    for name in ("config.json", "preprocessor_config.json", "pytorch_model.bin"):
        shutil.copyfile(hf_original / "snapshots" / revision / name, snapshot / name)
    titan = root / "inputs/initial_titanet.nemo"
    shutil.copyfile(initial_titan, titan)
    assert sha(titan) == sha(initial_titan)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "tmp" in path.relative_to(root).parts or path.parent in (copied_audio, copied_labels):
            continue
        if "envs" in path.relative_to(root).parts or "notebook_venv" in path.relative_to(root).parts or "__pycache__" in path.relative_to(root).parts or path.suffix == ".ipynb" or path.name == "SHA256SUMS.txt":
            continue
        manifests.append({"path": str(path.relative_to(root)), "sha256": sha(path),
                          "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns})
    atomic(root / "input_closure.json", {"schema_version": 1, "inputs": manifests,
           "training_calls": 29200, "organizer_validation_used_for_fit": False,
           "hardlink_read_only_policy": "training opens provided source recordings/labels read-only"}, once=True)
    atomic(root / "tmp/prepare.terminal.json", {"status": "complete", "pid": os.getpid(),
           "updated_at_utc": now(), "input_closure_sha256": sha(root / "input_closure.json")}, once=True)


def verify_inputs(root, branch):
    started = time.monotonic()
    seal = json.loads((root / "input_closure.json").read_text())
    # Every referenced input is rehashed before each new expensive GPU stage.
    for i, row in enumerate(seal["inputs"], 1):
        path = root / row["path"]
        assert path.is_file() and path.stat().st_size == row["bytes"], row["path"]
        if row["path"].startswith("inputs/Training/"):
            assert path.stat().st_mtime_ns == row["mtime_ns"], row["path"]
        assert sha(path) == row["sha256"], row["path"]
        if i == 1 or i % 2000 == 0 or i == len(seal["inputs"]):
            status(root, branch + "_input_verify", i, len(seal["inputs"]), started, resource=resources())
    for branch in BRANCHES:
        output = root / "new_run" / branch
        if not (root / "tmp" / (branch + ".terminal.json")).exists():
            assert not output.exists(), f"write-once output is already present: {output}"


def run_branch(root, branch):
    root = Path(root).resolve()
    assert branch in BRANCHES
    if branch == "titanet":
        run_branch(root, "titanet_benchmark")
    assert not (root / "tmp" / (branch + ".terminal.json")).exists(), "stage cannot be reused"
    assert not (root / "new_run" / branch).exists(), "output cannot be reused"
    started = time.monotonic()
    verify_inputs(root, branch)
    while True:
        snapshot = resources()
        # TitaNet batch8 without accumulation peaks near 18GiB at the 60s cap.
        uuid = choose_gpu(snapshot, 21000 if branch.startswith("titanet") else 12000)
        if uuid:
            break
        status(root, branch, 0, 5475 if branch != "titanet" else 10950, started,
               stage="waiting_for_idle_gpu", resource=snapshot)
        time.sleep(30)
    atomic(root / "tmp" / (branch + ".preflight.json"),
           {"schema_version": 1, "branch": branch, "selected_uuid": uuid,
            "input_closure_sha256": sha(root / "input_closure.json"), "resource": snapshot}, once=True)
    common = ["--audio_dir", str(root / "inputs/Training/audio"), "--label_dir", str(root / "inputs/Training/label"),
              "--split_manifest", str(root / "training/split_manifest.json")]
    mapping = {"wavlm": ("m1_full_training_all_unfrozen", "m1_full_training_all_unfrozen_3epoch_protocol_20260918"),
               "mask_drop": ("m1_mask_drop_full_finetune", "m1_mask_drop_660hz_full_finetune_20260919_protocol"),
               "titanet_benchmark": ("m1_titanet_full_finetune", "m1_titanet_full_training_all_20260918_protocol"),
               "titanet": ("m1_titanet_full_finetune", "m1_titanet_full_training_all_20260918_protocol")}
    module, protocol = mapping[branch]
    runtime = json.loads((root / "runtime.json").read_text())
    python = runtime["titanet_python"] if branch.startswith("titanet") else runtime["wavlm_python"]
    args = [python, "-u", "-m", "src." + module] + common + ["--protocol", str(root / "training/protocol" / (protocol + ".json"))]
    output = root / "new_run" / branch
    if branch.startswith("titanet"):
        args += ["--model_path", str(root / "inputs/initial_titanet.nemo"), "--fit_scope", "all_training", "--output_dir", str(output)]
        if branch == "titanet_benchmark":
            args += ["--benchmark_only"]
    else:
        args += ["--out_dir", str(output)]
        if branch == "mask_drop":
            args += ["--repo_root", str(root / "training/source")]
    inner_args = args[4:]
    args = [python, "-u", str(root / "train_support.py"), "worker", "--root", str(root),
            "--branch", branch, "--arguments", json.dumps(inner_args)]
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": uuid, "HF_HOME": str(root / "inputs/hf"), "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS),
                "OPENBLAS_NUM_THREADS": str(THREADS), "NUMEXPR_NUM_THREADS": str(THREADS)})
    lines = queue.Queue()
    with (root / "tmp" / (branch + ".run.log")).open("x", buffering=1) as log:
        child = subprocess.Popen(args, cwd=root / "training/source", env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
        (root / "tmp" / (branch + ".pid")).write_text(str(child.pid) + "\n")
        atomic(root / "tmp" / (branch + ".execution.json"),
               {"command": args, "pid": child.pid, "uuid": uuid, "runtime_python": python, "started_at_utc": now()}, once=True)
        def pump():
            for line in child.stdout:
                lines.put(line)
            lines.put(None)
        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        heartbeat = 0
        stream_done = False
        live_path = output / ("status.live.json" if branch == "titanet" else "live_status.json")
        try:
            while child.poll() is None or not stream_done:
                try:
                    line = lines.get(timeout=1)
                    if line is None:
                        stream_done = True
                    else:
                        log.write(line); print(line, end="", flush=True)
                except queue.Empty:
                    pass
                if time.monotonic() - heartbeat >= 30:
                    try:
                        inner = json.loads(live_path.read_text()) if live_path.exists() else {}
                        step = inner.get("step", 0)
                        total = inner.get("total", 5475 if branch != "titanet" else 3650)
                        if branch == "titanet":
                            step += inner.get("epoch", 0) * total
                            total *= 3
                        snapshot = resources()
                        updated = inner.get("updated_at_utc")
                        age = ((datetime.now(timezone.utc) - datetime.fromisoformat(updated.replace("Z", "+00:00"))).total_seconds()
                               if updated else None)
                        value = {"trainer_pid": child.pid, "child_alive": child.poll() is None,
                                 "trainer_status": inner, "resource": snapshot,
                                 "selected_uuid": uuid, "threads": THREADS,
                                 "trainer_status_age_seconds": age, "progress_silent_over_60_seconds": age is None or age > 60}
                        status(root, branch, step, total, started, **value)
                        log.write(json.dumps({"observer_at_utc": now(), **value}, ensure_ascii=False) + "\n")
                    except Exception as observation_error:
                        message = {"phase": "observer_error", "error": repr(observation_error), "pid": child.pid, "updated_at_utc": now()}
                        print(json.dumps(message), flush=True); log.write(json.dumps(message)+"\n")
                    heartbeat = time.monotonic()
            code = child.wait()
            report = output / ("benchmark.json" if branch == "titanet_benchmark" else
                               "run_manifest.json" if branch == "titanet" else "training_report.json")
            if code or not report.is_file() or json.loads(report.read_text()).get("status") != "complete":
                raise RuntimeError(f"{branch} failed: exit={code}, report={report}")
            print(report.read_text(), flush=True)
            if branch == "titanet":
                print((output / "run.log").read_text(), flush=True)
            if branch == "titanet_benchmark":
                assert json.loads(report.read_text())["selected"] == {"batch_size": 8, "gradient_accumulation": 1}
                assert (output / "rng.pt").is_file()
            # nvidia-smi reports host PIDs, not container child PIDs. Record the
            # device snapshot after exact child exit; next stage requires an empty device.
            released = resources()
            atomic(root / "tmp" / (branch + ".terminal.json"),
                   {"schema_version": 1, "status": "complete", "exit_code": code, "pid": child.pid,
                    "updated_at_utc": now(), "report_sha256": sha(report), "elapsed_seconds": time.monotonic() - started,
                    "gpu_release_snapshot": released,
                    "rng_sha256": sha(output / "rng.pt") if branch == "titanet_benchmark" else None}, once=True)
        except BaseException:
            if child.poll() is None:
                child.terminate()  # Only our exact child; never signal an external PID.
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait(timeout=30)
            atomic(root / "tmp" / (branch + ".terminal.json"),
                   {"schema_version": 1, "status": "failed", "pid": child.pid, "exit_code": child.poll(),
                    "updated_at_utc": now(), "error": traceback.format_exc()}, once=True)
            raise


def worker(root, branch, arguments):
    """Apply thread limits and a resource observation hook; preserve all model math/RNG."""
    import torch
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(root / "training/source"))
    modules = {"wavlm": "m1_full_training_all_unfrozen", "mask_drop": "m1_mask_drop_full_finetune",
               "titanet_benchmark": "m1_titanet_full_finetune",
               "titanet": "m1_titanet_full_finetune"}
    module = importlib.import_module("src." + modules[branch])
    print(json.dumps({"phase": "runtime", "branch": branch, "torch": torch.__version__,
                      "torch_threads": torch.get_num_threads(), "pid": os.getpid(),
                      "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]}), flush=True)
    if branch.startswith("titanet"):
        import numpy as np
        benchmark = module._benchmark_model
        def observed_benchmark(*args, **kwargs):
            if branch == "titanet_benchmark":
                result = benchmark(*args, **kwargs)
                destination = root / "new_run/titanet_benchmark/rng.pt"
                assert not destination.exists()
                partial = destination.with_name(destination.name + ".partial")
                torch.save({"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                            "numpy": np.random.get_state(), "python": random.getstate()}, partial)
                os.replace(partial, destination)
            else:
                prior = root / "new_run/titanet_benchmark"
                terminal = json.loads((root / "tmp/titanet_benchmark.terminal.json").read_text())
                assert terminal["status"] == "complete"
                assert sha(prior / "benchmark.json") == terminal["report_sha256"]
                assert sha(prior / "rng.pt") == terminal["rng_sha256"]
                # Restore exactly the RNG state consumed by the original synthetic
                # benchmark, so the following model/head initialization is unchanged.
                rng = torch.load(prior / "rng.pt", map_location="cpu", weights_only=False)
                torch.set_rng_state(rng["cpu"]); torch.cuda.set_rng_state_all(rng["cuda"])
                np.random.set_state(rng["numpy"]); random.setstate(rng["python"])
                target = Path(args[2])
                assert not target.exists()
                partial = target.with_name(target.name + ".partial")
                shutil.copyfile(prior / "benchmark.json", partial)
                os.replace(partial, target)
                result = json.loads(target.read_text())
                print("Using completed synthetic benchmark after fresh GPU preflight; original post-benchmark RNG restored.", flush=True)
            return result
        module._benchmark_model = observed_benchmark
    sys.argv = [modules[branch]] + arguments
    module.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("worker",))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--branch", choices=BRANCHES)
    parser.add_argument("--arguments")
    options = parser.parse_args()
    worker(options.root, options.branch, json.loads(options.arguments))
