"""Mission 3 inference: call transcripts -> 9 symptoms (multi-label) with the configured ensemble.

    python inference.py --audio_dir {wav folder} --label_dir {json folder} --ckpt_path {checkpoint folder} --output ./outputs/mission3.csv
    python inference.py --label_dir data/valid/label --ckpt_path weights --evaluate

Each member model produces sigmoid probabilities; per symptom they are mixed with
the a/n weights in config/ensemble.yaml and cut at the configured threshold (0.5).
The CSV has columns ``label file name, symptom`` (utf-8-sig), symptoms written as
``['구토', '오심']`` and ``[]`` when nothing passes.
"""

from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models import PREDICTORS  # noqa: E402
from preprocess import load_calls, raw_text  # noqa: E402


def load_config(path: Path) -> tuple[dict, np.ndarray]:
    """앙상블 설정 YAML을 읽고 증상별 혼합 가중치를 검증해 행렬로 만든다.

    가중치는 "a/n" 분수 문자열로 적고, 증상마다 모든 모델을 빠짐없이 나열하며 음수가 없고 합이 정확히 1이어야 한다.
    반환: (설정 dict, 가중치 [모델 수, 증상 수]). 모델 순서는 설정의 models 순서다.
    """
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    names, symptoms = list(config["models"]), config["symptoms"]
    if set(config["weights"]) != set(symptoms):
        raise ValueError("weights must list every symptom")
    weights = np.zeros((len(names), len(symptoms)))
    for c, symptom in enumerate(symptoms):
        row = config["weights"][symptom]
        if set(row) != set(names):
            raise ValueError(f"{symptom}: weights must name exactly {names}")
        fractions = [Fraction(str(row[name])) for name in names]
        if sum(fractions) != 1 or min(fractions) < 0:
            raise ValueError(f"{symptom}: weights must be non-negative and sum to 1")
        weights[:, c] = [float(f) for f in fractions]
    return config, weights


def f1_report(labels: np.ndarray, predictions: np.ndarray, symptoms: list[str]) -> dict:
    """증상별 F1과 그 단순 평균(Macro-F1, 대회 지표)을 계산한다.

    labels, predictions: bool [calls, 증상 수]. F1 = 2·TP / (정답 수 + 예측 수)이며, 둘 다 0이면 0으로 둔다.
    """
    tp = (labels & predictions).sum(0)
    per = 2 * tp / np.maximum(labels.sum(0) + predictions.sum(0), 1)
    return {"macro_f1": float(per.mean()), "per_class_f1": dict(zip(symptoms, per.round(4).tolist()))}


def predict_probabilities(config: dict, calls: list[tuple[str, dict]], ckpt_path: Path, device, default_batch: int) -> np.ndarray:
    """설정의 모델을 차례로 불러 통화별 sigmoid 확률을 계산한다.

    모든 모델이 같은 입력(preprocess.raw_text)을 읽는다. 설정의 체크포인트 경로는 ckpt_path 기준 상대 경로다.
    GPU 메모리를 아끼려고 모델 하나가 끝나면 메모리를 비우고 다음 모델을 올린다.
    반환: [모델 수, calls, 증상 수], 설정의 models 순서.
    """
    probabilities = []
    texts = [raw_text(annotation) for _, annotation in calls]
    for name, spec in config["models"].items():
        started = time.time()
        batch = int(spec.get("batch", default_batch))
        probabilities.append(PREDICTORS[spec["type"]](spec, ckpt_path, texts, config["symptoms"], device, batch))
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{name}: done in {time.time() - started:.0f}s", flush=True)
    return np.stack(probabilities)


def main() -> None:
    """명령행 진입점: JSON 읽기 → 모델별 확률 → 증상별 가중 평균 → threshold 판정 → CSV 저장.

    --save-probabilities면 모델별·혼합 확률을 같은 이름의 .npz로, --evaluate면 JSON의 symptom 필드로 Macro-F1을 출력한다.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio_dir", type=Path, default=None,
                        help="wav folder; accepted for the submission command but unused (every model reads the JSON transcripts)")
    parser.add_argument("--label_dir", type=Path, default=ROOT / "data" / "valid" / "label",
                        help="folder holding the call label *.json files (default ./data/valid/label)")
    parser.add_argument("--ckpt_path", type=Path, default=ROOT / "weights",
                        help="checkpoint folder holding team_sam/ and qwen3_4b_1024_tw_raw/ (default ./weights)")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "ensemble.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "mission3.csv")
    parser.add_argument("--batch", type=int, default=16, help="default batch size when a model sets none")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-probabilities", action="store_true", help="also write per-model probabilities (.npz)")
    parser.add_argument("--evaluate", action="store_true", help="score against the JSON 'symptom' field")
    args = parser.parse_args()

    config, weights = load_config(args.config)
    symptoms, threshold = config["symptoms"], float(config["threshold"])
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if not args.ckpt_path.is_dir():
        raise NotADirectoryError(f"--ckpt_path must be the checkpoint folder (team_sam/, qwen3_4b_1024_tw_raw/): {args.ckpt_path}")
    calls = load_calls(args.label_dir)
    print(f"calls={len(calls)} from {args.label_dir} ckpt={args.ckpt_path} device={device}", flush=True)

    probabilities = predict_probabilities(config, calls, args.ckpt_path, device, args.batch)
    mixed = np.einsum("mc,mrc->rc", weights, probabilities)
    predictions = mixed > threshold

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label file name", "symptom"])
        for (filename, _), row in zip(calls, predictions):
            writer.writerow([filename, str([s for s, hit in zip(symptoms, row) if hit])])
    print(f"wrote {len(calls)} rows -> {args.output}", flush=True)

    if args.save_probabilities:
        np.savez_compressed(args.output.with_suffix(".npz"), files=np.asarray([f for f, _ in calls]),
                            models=np.asarray(list(config["models"])), probabilities=probabilities, mixed=mixed)
    if args.evaluate:
        labels = np.asarray([[s in (a.get("symptom") or []) for s in symptoms] for _, a in calls])
        report = f1_report(labels, predictions, symptoms)
        print(f"Macro-F1 @{threshold} = {report['macro_f1']:.6f}  {report['per_class_f1']}")


if __name__ == "__main__":
    main()
