"""Preparation and export steps around the team_sam training notebook (called by train_all.sh).

    python team_sam_train/steps.py frame  --cache work/team_sam/cache [--data ./data]
    python team_sam_train/steps.py export --cache work/team_sam/cache --weights-dir work/team_sam/weights
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "train_common"))

from build_frame import SYMPTOMS, find_label_dir  # noqa: E402
from runner import replace, replace_files  # noqa: E402

RECIPE = "klue/roberta-large + TAPT + pos_weight BCE + SAM(rho .05) 3ep, threshold 0.5"
BACKBONE_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json"]
# 제출 체크포인트 이름 → 학습 캐시의 체크포인트 이름 (seed 0: train.ipynb, seed 44: vendor/m3_bert.py)
CHECKPOINTS = {"sam3ep_s0.pt": "m3_nb_sam3ep_s0.pt", "sam3ep_s44.pt": "m3_sam3ep_s44.pt"}


def build_frame(data: Path, cache: Path) -> Path:
    """팀원 학습 프레임 calls.parquet을 cache에 만든다(팀원 scripts/manifest.py와 같은 열·행 순서).

    train 29,200건은 splits/fit.txt, dev.txt 고정 목록으로 fit 26,284 / dev 2,916에 나눈다.
    {data}/valid는 fold "valid"로 두고 점수 계산에만 쓴다.
    text는 발화 원문을 파일 순서대로 공백 연결한 문자열이다.
    """
    import pandas as pd

    fit = set((HERE / "splits" / "fit.txt").read_text(encoding="utf-8").split())
    dev = set((HERE / "splits" / "dev.txt").read_text(encoding="utf-8").split())
    rows = []
    for split in ("train", "valid"):
        for path in sorted(find_label_dir(data, split).glob("*.json")):
            j = json.loads(path.read_text(encoding="utf-8"))
            cid = path.stem
            if split == "train":
                fold = "dev" if cid in dev else "fit" if cid in fit else None
                if fold is None:
                    raise ValueError(f"{cid} is not in the teammate fit/dev split")
            else:
                fold = "valid"
            rows.append((cid, split, j.get("gender"),
                         "|".join(sorted(set(j.get("symptom") or []) & set(SYMPTOMS))),
                         len(j["utterances"]), j["endAt"] - j["startAt"],
                         " ".join(u["text"] for u in j["utterances"]), fold))
    frame = pd.DataFrame(rows, columns=["call_id", "split", "gender", "symptoms", "n_utt", "dur_ms", "text", "fold"])
    counts = frame.fold.value_counts().to_dict()
    if counts.get("fit") != len(fit) or counts.get("dev") != len(dev) or not counts.get("valid"):
        raise ValueError(f"unexpected fold sizes {counts}; need all 29,200 train calls and a non-empty valid split")
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / "calls.parquet"
    frame.to_parquet(output)
    print(f"frame {counts} -> {output}", flush=True)
    return output


def export(cache: Path, weights_dir: Path) -> None:
    """학습한 체크포인트를 FP16으로 바꿔 weights_dir/team_sam/에 추론 코드가 읽는 형식으로 저장한다.

    state의 실수 텐서를 half로 줄이고 model 키를 "backbone"으로 둔다.
    TAPT 인코더의 config·tokenizer(가중치 제외)를 team_sam/backbone/에 복사한다. 인코더 가중치는 체크포인트 state에 들어 있다.
    """
    import torch

    target = weights_dir / "team_sam"
    for name, source in CHECKPOINTS.items():
        checkpoint = torch.load(cache / source, map_location="cpu", weights_only=False)
        shared = {
            "model": "backbone",
            "state": {k: v.half() if v.is_floating_point() else v for k, v in checkpoint["state"].items()},
            "th": checkpoint["th"], "symptoms": checkpoint["symptoms"], "maxlen": checkpoint["maxlen"], "recipe": RECIPE,
        }
        exported = cache / f"{name}.fp16.tmp"
        torch.save(shared, exported)
        replace(exported, target / name)
        exported.unlink()
    replace_files(cache / "tapt_rl", target / "backbone", BACKBONE_FILES)


def main() -> None:
    """명령행 진입점: frame(학습 프레임 생성) 또는 export(FP16 내보내기)를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["frame", "export"])
    parser.add_argument("--cache", type=Path, required=True, help="DCC_CACHE folder of the teammate scripts")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "work" / "team_sam" / "weights")
    args = parser.parse_args()
    if args.step == "frame":
        build_frame(args.data.resolve(), args.cache.resolve())
    else:
        export(args.cache.resolve(), args.weights_dir.resolve())


if __name__ == "__main__":
    main()
