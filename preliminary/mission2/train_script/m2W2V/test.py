from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import to_absolute_path
from omegaconf import OmegaConf
from transformers import Trainer, TrainingArguments, set_seed

from m2w2v.data import (
    RoleAudioDataset,
    W2VBertDataCollator,
    discover_utterances,
    load_feature_extractor,
)
from m2w2v.io import infer_run_directory, write_json
from m2w2v.metrics import (
    classification_metrics,
    compute_optimized_metrics,
    find_best_accuracy_threshold,
    positive_probabilities,
)
from m2w2v.modeling import W2VBertForRoleClassification


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Evaluate a role-classification checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model or checkpoint-N")
    parser.add_argument(
        "--output-dir", default=None, help="Defaults to the checkpoint run directory"
    )
    parser.add_argument("--config-name", default="test")
    return parser.parse_known_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args, overrides = parse_args()
    project_root = Path(__file__).resolve().parent
    with initialize_config_dir(version_base="1.3", config_dir=str(project_root / "configs")):
        cfg = compose(config_name=args.config_name, overrides=overrides)

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else infer_run_directory(checkpoint)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_test_config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8"
    )

    set_seed(int(cfg.seed))
    model = W2VBertForRoleClassification.from_pretrained(checkpoint)
    try:
        feature_extractor = load_feature_extractor(str(checkpoint))
    except OSError:
        feature_extractor = load_feature_extractor(model.config.base_model_name)

    data_root = to_absolute_path(str(cfg.data.root))
    items = discover_utterances(
        data_root,
        str(cfg.data.eval_split),
        strict=bool(cfg.data.strict),
        limit=cfg.data.max_eval_samples,
    )
    dataset = RoleAudioDataset(
        items,
        target_sample_rate=int(cfg.data.sample_rate),
        min_duration_seconds=float(cfg.data.min_duration_seconds),
        max_duration_seconds=float(cfg.data.max_duration_seconds),
        crop=str(cfg.data.eval_crop),
    )
    collator = W2VBertDataCollator(feature_extractor, int(cfg.data.sample_rate))

    cuda_available = torch.cuda.is_available()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir / ".test_trainer"),
            per_device_eval_batch_size=int(cfg.batch_size),
            dataloader_num_workers=int(cfg.num_workers),
            dataloader_persistent_workers=int(cfg.num_workers) > 0,
            dataloader_pin_memory=cuda_available,
            bf16=bool(cfg.bf16 and cuda_available),
            tf32=bool(cfg.tf32 and cuda_available),
            remove_unused_columns=False,
            label_names=["labels"],
            report_to=[],
        ),
        data_collator=collator,
        compute_metrics=compute_optimized_metrics,
    )
    result = trainer.predict(dataset, metric_key_prefix="test")
    logits = result.predictions[0] if isinstance(result.predictions, tuple) else result.predictions
    probabilities = positive_probabilities(logits)
    stored_threshold = float(getattr(model.config, "decision_threshold", 0.5))
    optimized_threshold, _ = find_best_accuracy_threshold(probabilities, result.label_ids)
    fixed_metrics = classification_metrics(probabilities, result.label_ids, stored_threshold)
    optimized_metrics = classification_metrics(probabilities, result.label_ids, optimized_threshold)
    predictions = (probabilities >= stored_threshold).astype(int)

    csv_path = output_dir / "test_predictions.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["audio_file", "startAt", "endAt", "speaker"],
        )
        writer.writeheader()
        for item, prediction in zip(items, predictions, strict=True):
            writer.writerow(
                {
                    "audio_file": item.audio_file,
                    "startAt": item.start_at,
                    "endAt": item.end_at,
                    "speaker": int(prediction),
                }
            )

    metrics = {
        "checkpoint": str(checkpoint),
        "num_test_utterances": len(items),
        "stored_threshold": stored_threshold,
        "metrics_at_stored_threshold": fixed_metrics,
        "optimized_threshold_on_test": optimized_threshold,
        "metrics_at_optimized_threshold": optimized_metrics,
        "predictions_csv": str(csv_path),
    }
    write_json(output_dir / "test_metrics.json", metrics)
    logging.info("Test accuracy: %.6f", fixed_metrics["accuracy"])
    logging.info("Predictions written to %s", csv_path)


if __name__ == "__main__":
    main()
