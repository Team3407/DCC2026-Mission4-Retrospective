"""Mission 2 (caller=1 / 119 responder=0) inference.

    python mission2/inference.py --audio_dir {wav} --label_dir {json} \
        --ckpt_path mission2.zip --output ./outputs/mission2.csv

Only startAt/endAt are read from the label JSON. Requires a CUDA GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# All weights, configs and preprocessors are read from the checkpoint ZIP; never reach the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.m2_submission_v3m_m import run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio_dir", type=Path, required=True)
    parser.add_argument("--label_dir", type=Path, required=True)
    parser.add_argument("--ckpt_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probabilities_out", type=Path, help="optional NPZ of p_final/p_ref/p_M")
    args = parser.parse_args()
    started = time.monotonic()

    def log(message: str) -> None:
        print(f"[{time.monotonic() - started:8.1f}s] {message}", flush=True)

    report = run(args.audio_dir, args.label_dir, args.ckpt_path, args.output,
                 probabilities_out=args.probabilities_out, log=log)
    report["elapsed_seconds"] = round(time.monotonic() - started, 1)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
