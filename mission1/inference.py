"""Mission 1 — 신고자 성별 분류 추론 (최종 모델 schema34).

실행 예:
    python inference.py \
        --audio_dir {wav 폴더} --label_dir {json 폴더} \
        --ckpt_path checkpoint.pt \
        --output ./outputs/mission1.csv

- --ckpt_path 는 export_checkpoint.py로 만든 .pt/.pth/.ckpt 또는 기존 ZIP/폴더를 받는다.
- 모든 가중치·config·전처리 설정은 checkpoint 안에 있고 인터넷 접속을 하지 않는다.
- 출력 CSV: `audio file name,gender` (통화 1건 = 1행, gender는 M/F).
- 판정 기준: 결합 확률 P(여성) >= 0.5 이면 F, 아니면 M.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

# 사전학습 모델을 인터넷에서 받지 않도록 오프라인 모드를 강제한다.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import m1_schema34 as model  # noqa: E402


def resolve_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def open_checkpoint(path: Path, workdir: Path) -> Path:
    """가중치·설정이 함께 든 checkpoint 파일을 열고 manifest 계약을 확인한다."""
    from checkpoint_io import load_checkpoint
    root = load_checkpoint(path, workdir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    # 코드에 고정한 결합 가중치·threshold·batch가 checkpoint 선언과 같은지 확인한다.
    if (
        manifest.get("schema_version") != 34
        or tuple(manifest.get("ensemble_weights", ())) != model.FUSION_WEIGHTS
        or float(manifest.get("threshold", -1)) != model.THRESHOLD
        or int(manifest.get("deployment_batch_size", -1)) != model.BATCH_SIZE
    ):
        raise ValueError("checkpoint manifest does not match the schema34 contract")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Mission 1 caller gender inference (schema34)")
    parser.add_argument("--audio_dir", type=Path, required=True)
    parser.add_argument("--label_dir", type=Path, required=True)
    parser.add_argument("--ckpt_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--threads", type=int, default=8, help="CPU torch threads")
    parser.add_argument("--probabilities_out", type=Path, default=None,
                        help="(선택) 분기별·결합 확률을 npz로 저장")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    pairs = model.paired_inputs(args.audio_dir, args.label_dir)
    if not pairs:
        raise SystemExit("no WAV/JSON pairs found")
    print(f"Mission 1 schema34: {len(pairs):,} calls, device={device}, batch={model.BATCH_SIZE}", flush=True)

    started = time.monotonic()
    with tempfile.TemporaryDirectory() as workdir:
        ckpt = open_checkpoint(args.ckpt_path, Path(workdir))
        members, fused, timings = model.run(pairs, ckpt, device, log=lambda m: print(m, flush=True))
    elapsed = time.monotonic() - started

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["audio file name", "gender"])
        for (wav_path, _), p in zip(pairs, fused):
            writer.writerow([wav_path.name, "F" if p >= model.THRESHOLD else "M"])
    if args.probabilities_out is not None:
        args.probabilities_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.probabilities_out, names=np.array([w.name for w, _ in pairs]),
                 member_probabilities=members, ensemble_probability=fused)

    branch = ", ".join(f"{k} {v:.1f}s" for k, v in timings.items())
    print(f"done: {len(pairs):,} calls in {elapsed:.1f}s ({elapsed / len(pairs):.3f}s/call; {branch}) -> {args.output}",
          flush=True)


if __name__ == "__main__":
    main()
