"""Shared dcc-m4-ledger registration for the training pipelines (run_accum.py, run_ef.py, run_qwen_xattn.py).

A run directory holds dev.npz / val.npz and the fixed-0.5 CSVs written by evaluate_xattn.score. The strict 4-1 CSV
is compared call-paired (bootstrap 2,000) against a registered strict CSV of a reference entry, the entry is
registered with tools/m4_register.py, and the ledger is committed and pushed under a cross-process file lock.
"""
from __future__ import annotations

import csv
import fcntl
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from tools.ledger.m4_format import SYMPTOMS, load_targets
from tools.ledger.m4_metrics import EvalSet, bootstrap, per_call_41

STRICT_EXTRAS = (
    ("41_p05", "4-1", "공지 준수: 원확률>=.5, fallback 없음"),
    ("41_platt05", "4-1", "공지 준수: dev Platt확률>=.5, fallback/top-k 없음"),
    ("42_conf05", "4-2", "공지 준수: 중단과판정>=.5, fallback 없음"),
)


def strict_rows(target: EvalSet, rows) -> np.ndarray:
    """Per-call strict 4-1 of label_file/step/symptom rows covering every Validation moment exactly once."""
    pred = np.zeros((int(target.n_utt.sum()), len(SYMPTOMS)), dtype=bool)
    seen = np.zeros(len(pred), dtype=bool)
    offsets = dict(zip(target.label_files, target.offsets[:-1]))
    for row in rows:
        i = int(offsets[row["label_file"]]) + int(row["step"]) - 1
        if seen[i]:
            raise ValueError("duplicate prefix in strict CSV")
        seen[i] = True
        labels = set(filter(None, row["symptom"].split(";")))
        pred[i] = [label in labels for label in SYMPTOMS]
    if not seen.all():
        raise ValueError("strict CSV does not cover the evaluation set")
    return per_call_41(target, pred)


def reference_scores(ledger: Path, target: EvalSet, exp_id: str, csv_name: str) -> np.ndarray:
    with gzip.open(ledger / "probs" / exp_id / csv_name, "rt", encoding="utf-8", newline="") as f:
        return strict_rows(target, csv.DictReader(f))


def register_strict(*, root: Path, ledger: Path, run_dir: Path, exp_id: str, reference_id: str, reference_csv: str,
                    title: str, model: str, hypothesis: str, notes: str, code_ref: str) -> dict:
    """Register run_dir as exp_id (if not yet registered) and push; returns the paired comparison."""
    with open("/tmp/dcc-m4-ledger.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(["git", "pull", "--rebase"], cwd=ledger, check=True)
        target = EvalSet(*load_targets(str(root / "data/test/label")))
        reference = reference_scores(ledger, target, reference_id, reference_csv)
        with open(run_dir / "41_p05.csv", newline="", encoding="utf-8") as f:
            candidate = strict_rows(target, csv.DictReader(f))
        paired = bootstrap(target, reference, candidate, "4-1", 2000)
        (run_dir / "strict_vs_reference.json").write_text(json.dumps({"reference": reference_id, **paired}, indent=1))
        if not (ledger / "ledger" / "entries" / (exp_id + ".json")).exists():
            command = [sys.executable, "tools/m4_register.py", "--exp_id", exp_id, "--owner", "dev-jake-kim",
                       "--title", title, "--change", title, "--model", model,
                       "--train_data", "team_fit26284; team_dev2916/Validation 학습 제외",
                       "--hypothesis", hypothesis,
                       "--notes", notes + f" strict vs {reference_id}: {json.dumps(paired)}.",
                       "--status", "done" if paired["diff"] >= 0 else "failed",
                       "--code_ref", code_ref, "--baseline", reference_id,
                       "--val_npz", run_dir / "val.npz", "--dev_npz", run_dir / "dev.npz",
                       "--val_label_dir", root / "data/test/label", "--train_label_dir", root / "data/train/label"]
            for metric, mission, desc in STRICT_EXTRAS:
                command += ["--extra", f"{mission}:{metric}:{run_dir / (metric + '.csv')}",
                            "--extra_desc", f"{metric}={desc}"]
            command += ["--adopt", "41_p05", "--adopt", "42_conf05"]
            subprocess.run(list(map(str, command)), cwd=ledger, check=True)
        subprocess.run(["git", "add", f"ledger/entries/{exp_id}.json", f"probs/{exp_id}", "README.md"],
                       cwd=ledger, check=True)
        pending = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ledger)
        if pending.returncode == 1:
            subprocess.run(["git", "commit", "-m", "ledger: " + exp_id], cwd=ledger, check=True)
        elif pending.returncode:
            pending.check_returncode()
        subprocess.run(["git", "push"], cwd=ledger, check=True)
    return paired
