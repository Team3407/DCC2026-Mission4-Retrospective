"""Compare a new Mission 2 run against the reference outputs in this folder.

    python reference/compare_to_reference.py --probabilities new_run.npz \
        [--reference reference/official_run_20261010/probabilities.npz] [--label_dir {json folder}]

new_run.npz is what `mission2/inference.py --probabilities_out new_run.npz` writes
(audio_name, start_ms, end_ms, p_final, p_ref, p_M). The script checks row order,
reports per-probability max |diff| and 0.5-decision flips against the reference,
and, if --label_dir is given, the accuracy of both runs from the raw label JSONs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probabilities", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=HERE / "official_run_20261010" / "probabilities.npz")
    parser.add_argument("--label_dir", type=Path)
    args = parser.parse_args()
    new, ref = np.load(args.probabilities), np.load(args.reference)
    for key in ("audio_name", "start_ms", "end_ms"):
        if not np.array_equal(new[key], ref[key]):
            raise SystemExit(f"row order differs from the reference ({key})")
    print(f"rows {len(ref['p_final'])}: row keys identical")
    for key in ("p_ref", "p_M", "p_final"):
        a, b = np.asarray(new[key], np.float64), np.asarray(ref[key], np.float64)
        print(f"{key:8s} bitwise={np.array_equal(a, b)}  max|diff|={np.abs(a - b).max():.3e}  "
              f"0.5-flips={int(((a >= 0.5) != (b >= 0.5)).sum())}")
    if args.label_dir:
        truth = {}
        for path in sorted(args.label_dir.glob("*.json")):
            for utt in json.loads(path.read_text(encoding="utf-8"))["utterances"]:
                truth[(f"{path.stem}.wav", int(utt["startAt"]), int(utt["endAt"]))] = int(utt["speaker"])
        y = np.asarray([truth[(n, int(s), int(e))] for n, s, e in zip(ref["audio_name"], ref["start_ms"], ref["end_ms"])])
        for name, run in (("reference", ref), ("new", new)):
            correct = int(((np.asarray(run["p_final"]) >= 0.5).astype(int) == y).sum())
            print(f"{name:9s} correct {correct} / {len(y)} = {correct / len(y):.6f}")


if __name__ == "__main__":
    main()
