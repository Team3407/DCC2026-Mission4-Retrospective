"""사전학습 모델 다운로드 — 원 실험과 같은 커밋(revision)으로 고정하고 파일별 sha256을 _MANIFEST.json에 기록한다.

  uv run python download_models.py           # 3개: KLUE(F1·F2), Qwen3-1.7B(F3b), Qwen3-8B(AUX 생존분석)
  uv run python download_models.py --no-8b   # 8B 제외 (run_all.sh --no-aux로 기존 AUX 출력을 쓸 때)
받는 곳: $DCC_MODELS_ROOT/<org>__<name>/ (HF 캐시를 쓰지 않음). 이미 있고 sha256이 기록과 같으면 건너뛴다.
"""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"   # 다운로드 때만 온라인
os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "dcc-m4-hf-download"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from huggingface_hub import snapshot_download  # noqa: E402

# 원 실험에서 쓴 커밋 (서버 ~/lth/models/_MANIFEST.json, 2026-11-21 기록)
MODELS = {
    "klue/roberta-large": "28d911204e9022eda172571ca8cc61eaffd942f7",        # F1·F2 인코더 (337M)
    "Qwen/Qwen3-1.7B-Base": "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",      # F3b (1.7B, bf16 약 4GB)
}
MODELS_8B = {"Qwen/Qwen3-8B-Base": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"}   # AUX 생존분석 (16GB, 학습 때 NF4)
PATTERNS = ["*.safetensors", "*.safetensors.index.json", "config.json", "tokenizer*", "vocab*", "merges.txt",
            "special_tokens_map.json", "added_tokens.json", "*.model", "generation_config.json", "README.md", "LICENSE*"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 23), b""):
            h.update(c)
    return h.hexdigest()


def download(hf_id, rev, root: Path):
    target = root / hf_id.replace("/", "__")
    man_path = root / "_MANIFEST.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    old = man.get(target.name)
    if old and old.get("revision_resolved") == rev and all(
            (target / f["name"]).is_file() and sha256(target / f["name"]) == f["sha256"] for f in old["files"]):
        print(f"[건너뜀] {hf_id} @ {rev[:8]} — 이미 있고 sha256 일치")
        return
    print(f"[다운로드] {hf_id} @ {rev} → {target}", flush=True)
    snapshot_download(repo_id=hf_id, revision=rev, local_dir=target, allow_patterns=PATTERNS, max_workers=4)
    shutil.rmtree(target / ".cache", ignore_errors=True)
    if not (target / "model.safetensors").is_file() and not (target / "model.safetensors.index.json").is_file():
        raise RuntimeError(f"safetensors 가중치 없음: {target}")
    files = [{"name": str(p.relative_to(target)), "bytes": p.stat().st_size, "sha256": sha256(p)}
             for p in sorted(target.rglob("*")) if p.is_file()]
    man[target.name] = {"hf_id": hf_id, "dir": target.name, "revision_requested": rev, "revision_resolved": rev,
                        "downloaded_at": datetime.now().astimezone().isoformat(), "files": files,
                        "total_bytes": sum(f["bytes"] for f in files)}
    tmp = man_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(man_path)
    print(f"[완료] {hf_id}: 파일 {len(files)}개, {sum(f['bytes'] for f in files) / 2**30:.2f} GiB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-root", default=os.environ.get("DCC_MODELS_ROOT", str(Path(__file__).parent / "models")))
    ap.add_argument("--no-8b", action="store_true", help="Qwen3-8B-Base 제외(--no-aux 실행용)")
    a = ap.parse_args()
    root = Path(a.models_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    for hf_id, rev in {**MODELS, **({} if a.no_8b else MODELS_8B)}.items():
        download(hf_id, rev, root)


if __name__ == "__main__":
    main()
