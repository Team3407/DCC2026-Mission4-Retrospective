"""Create isolated training runtimes in the current machine; no fixed server paths."""
from pathlib import Path
import os
import json
import queue
import subprocess
import threading
import time
import sys
import venv


def logged(command, root, phase, env=None):
    """Keep pip/export progress observable even during a quiet subprocess."""
    from train_support import atomic, now
    path = root / "tmp" / (phase + ".run.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    q = queue.Queue()
    started = time.monotonic()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, env=env, bufsize=1, cwd=root)
    (root / "tmp" / (phase + ".pid")).write_text(str(process.pid))
    def pump():
        for line in process.stdout:
            q.put(line)
        q.put(None)
    threading.Thread(target=pump, daemon=True).start()
    last = 0
    done = False
    with path.open("x") as log:
        try:
            while process.poll() is None or not done:
                try:
                    line = q.get(timeout=1)
                    if line is None: done = True
                    else:
                        print(line, end="", flush=True); log.write(line); log.flush()
                except queue.Empty:
                    pass
                if time.monotonic() - last >= 30:
                    value = {"schema_version": 1, "status": "running", "phase": phase, "completed": 0,
                             "total": None, "elapsed_seconds": time.monotonic() - started,
                             "updated_at_utc": now(), "pid": process.pid, "throughput": None, "eta_seconds": None,
                             "resource": {"cpu_cores": os.cpu_count()}, "quiet_subprocess_possible": True}
                    atomic(root / "tmp" / (phase + ".live.json"), value)
                    print(json.dumps(value), flush=True); last = time.monotonic()
            code = process.wait()
            atomic(root / "tmp" / (phase + ".terminal.json"), {"status": "complete" if code == 0 else "failed",
                   "schema_version": 1, "exit_code": code, "pid": process.pid, "updated_at_utc": now()}, once=True)
            if code: raise subprocess.CalledProcessError(code, command)
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=30)
                except subprocess.TimeoutExpired: process.kill(); process.wait()
            raise


def setup(root, initial_titanet=None, wavlm_cache=None):
    from train_support import atomic
    root = Path(root)
    runtimes = {}
    for branch, version in (("wavlm", "5.8.1"), ("titanet", "4.51.3")):
        folder = root / "envs" / branch
        venv.EnvBuilder(with_pip=True).create(folder)
        python = str(folder / "bin/python")
        # ensurepip's bundled pip 23.0 rejects the current typing_extensions wheel on the
        # PyTorch index (metadata name normalization) and falls back to an unbuildable sdist.
        logged([python, "-m", "pip", "install", "pip==24.3.1"], root, branch + "_pip_upgrade")
        logged([python, "-m", "pip", "install", "torch==2.6.0", "torchaudio==2.6.0", "torchvision==0.21.0",
                "--index-url", "https://download.pytorch.org/whl/cu118"], root, branch + "_torch_install")
        packages = [f"transformers=={version}", "numpy==1.26.4", "scipy==1.15.3", "scikit-learn==1.7.2", "soundfile==0.13.1"]
        if branch == "titanet":
            packages += ["nemo_toolkit[asr]==2.4.0", "lightning==2.4.0", "huggingface_hub==0.36.2"]
        logged([python, "-m", "pip", "install", *packages], root, branch + "_packages_install")
        runtimes[branch + "_python"] = python
    atomic(root / "runtime.json", runtimes, once=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
    env.pop("HF_HUB_OFFLINE", None); env.pop("TRANSFORMERS_OFFLINE", None)
    if wavlm_cache is None:
        hub = root / "download_cache/hf/hub"
        revision = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
        script = ("from huggingface_hub import snapshot_download; from pathlib import Path; "
                  f"snapshot_download('microsoft/wavlm-base-plus-sv',revision={revision!r},cache_dir={str(hub)!r},"
                  "allow_patterns=['config.json','preprocessor_config.json','pytorch_model.bin']); "
                  f"p=Path({str(hub / 'models--microsoft--wavlm-base-plus-sv/refs')!r});p.mkdir(exist_ok=True);"
                  f"(p/'main').write_text({revision!r})")
        logged([runtimes["wavlm_python"], "-u", "-c", script], root, "download_wavlm", env)
        wavlm_cache = hub / "models--microsoft--wavlm-base-plus-sv"
    if initial_titanet is None:
        initial_titanet = root / "download_cache/initial_titanet.nemo"
        script = ("from pathlib import Path; from nemo.collections.asr.models import EncDecSpeakerLabelModel; "
                  f"p=Path({str(initial_titanet)!r});p.parent.mkdir(parents=True,exist_ok=True); "
                  "m=EncDecSpeakerLabelModel.from_pretrained(model_name='nvidia/speakerverification_en_titanet_large',map_location='cpu'); "
                  "m.save_to(str(p))")
        logged([runtimes["titanet_python"], "-u", "-c", script], root, "download_titanet", env)
    return Path(wavlm_cache), Path(initial_titanet)
