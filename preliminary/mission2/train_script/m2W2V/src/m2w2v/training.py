from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState

from .data import (
    RoleAudioDataset,
    W2VBertDataCollator,
    discover_utterances,
    load_feature_extractor,
    validate_disjoint_calls,
)
from .io import write_json
from .metrics import (
    classification_metrics,
    compute_optimized_metrics,
    find_best_accuracy_threshold,
    positive_probabilities,
)
from .modeling import W2VBertForRoleClassification

LOGGER = logging.getLogger(__name__)


class HydraTrainerLoggingCallback(TrainerCallback):
    """Copy Trainer metrics into Hydra's console and per-run log file."""

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del args, control, kwargs
        if not state.is_world_process_zero or not logs:
            return
        metrics = {key: value for key, value in logs.items() if key != "total_flos"}
        LOGGER.info("Trainer metrics: %s", metrics)


def build_model(cfg: DictConfig) -> W2VBertForRoleClassification:
    checkpoint_cfg = cfg.model.sv_checkpoint
    checkpoint_path = (
        to_absolute_path(str(checkpoint_cfg.path)) if checkpoint_cfg.path is not None else None
    )
    model = W2VBertForRoleClassification.from_initial_checkpoint(
        base_model_name=str(cfg.model.base_model_name),
        initialization=str(cfg.model.initialization),
        sv_checkpoint_path=checkpoint_path,
        sv_checkpoint_repo_id=str(checkpoint_cfg.repo_id),
        sv_checkpoint_filename=str(checkpoint_cfg.filename),
        adapter_dim=int(cfg.model.adapter_dim),
        embedding_dim=int(cfg.model.embedding_dim),
        classifier_hidden_dim=int(cfg.model.classifier_hidden_dim),
        classifier_dropout=float(cfg.model.classifier_dropout),
        freeze_backbone=bool(cfg.model.freeze_backbone),
        freeze_sv_frontend=bool(cfg.model.freeze_sv_frontend),
    )
    if bool(cfg.model.gradient_checkpointing) or bool(cfg.training.gradient_checkpointing):
        model.gradient_checkpointing_enable()
    return model


def build_datasets(cfg: DictConfig) -> tuple[RoleAudioDataset, RoleAudioDataset, list, list]:
    data_root = to_absolute_path(str(cfg.data.root))
    train_items = discover_utterances(
        data_root,
        str(cfg.data.train_split),
        strict=bool(cfg.data.strict),
        limit=cfg.data.max_train_samples,
    )
    eval_items = discover_utterances(
        data_root,
        str(cfg.data.eval_split),
        strict=bool(cfg.data.strict),
        limit=cfg.data.max_eval_samples,
    )
    if bool(cfg.data.enforce_disjoint_splits):
        validate_disjoint_calls(train_items, eval_items)
    common: dict[str, Any] = {
        "target_sample_rate": int(cfg.data.sample_rate),
        "min_duration_seconds": float(cfg.data.min_duration_seconds),
        "max_duration_seconds": float(cfg.data.max_duration_seconds),
    }
    train_dataset = RoleAudioDataset(train_items, crop=str(cfg.data.train_crop), **common)
    eval_dataset = RoleAudioDataset(eval_items, crop=str(cfg.data.eval_crop), **common)
    return train_dataset, eval_dataset, train_items, eval_items


def build_training_arguments(cfg: DictConfig, run_dir: Path) -> TrainingArguments:
    cuda_available = torch.cuda.is_available()
    bf16 = bool(cfg.training.bf16 and cuda_available)
    fp16 = bool(cfg.training.fp16 and cuda_available)
    tf32 = bool(cfg.training.tf32 and cuda_available)
    if not cuda_available:
        LOGGER.warning("CUDA is unavailable; BF16/FP16/TF32 have been disabled")

    return TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        logging_dir=str(run_dir / "logs"),
        run_name=run_dir.name,
        num_train_epochs=float(cfg.training.num_train_epochs),
        learning_rate=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.weight_decay),
        warmup_ratio=float(cfg.training.warmup_ratio),
        per_device_train_batch_size=int(cfg.training.per_device_train_batch_size),
        per_device_eval_batch_size=int(cfg.training.per_device_eval_batch_size),
        gradient_accumulation_steps=int(cfg.training.gradient_accumulation_steps),
        dataloader_num_workers=int(cfg.training.dataloader_num_workers),
        dataloader_persistent_workers=bool(cfg.training.dataloader_persistent_workers),
        dataloader_pin_memory=cuda_available,
        bf16=bf16,
        fp16=fp16,
        tf32=tf32,
        gradient_checkpointing=bool(cfg.training.gradient_checkpointing),
        max_grad_norm=float(cfg.training.max_grad_norm),
        eval_strategy=str(cfg.training.eval_strategy),
        save_strategy=str(cfg.training.save_strategy),
        logging_strategy=str(cfg.training.logging_strategy),
        logging_steps=int(cfg.training.logging_steps),
        save_total_limit=int(cfg.training.save_total_limit),
        load_best_model_at_end=bool(cfg.training.load_best_model_at_end),
        metric_for_best_model=str(cfg.training.metric_for_best_model),
        greater_is_better=bool(cfg.training.greater_is_better),
        report_to=list(cfg.training.report_to),
        remove_unused_columns=False,
        label_names=["labels"],
        optim="adamw_torch_fused" if cuda_available else "adamw_torch",
        seed=int(cfg.seed),
        data_seed=int(cfg.seed),
        save_safetensors=True,
        ddp_find_unused_parameters=False,
    )


def run_training(cfg: DictConfig, run_dir: Path) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(int(cfg.seed))
    (run_dir / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True),
        encoding="utf-8",
    )

    train_dataset, eval_dataset, train_items, eval_items = build_datasets(cfg)
    LOGGER.info("Loaded %d train and %d test utterances", len(train_dataset), len(eval_dataset))

    feature_extractor = load_feature_extractor(str(cfg.model.base_model_name))
    collator = W2VBertDataCollator(feature_extractor, int(cfg.data.sample_rate))
    model = build_model(cfg)
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    LOGGER.info("Trainable parameters: %s / %s (%.2f%%)", trainable, total, 100 * trainable / total)

    arguments = build_training_arguments(cfg, run_dir)
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=compute_optimized_metrics,
        callbacks=[HydraTrainerLoggingCallback()],
    )
    train_result = trainer.train()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.state.save_to_json(str(run_dir / "trainer_state.json"))

    prediction = trainer.predict(eval_dataset, metric_key_prefix="selection")
    logits = (
        prediction.predictions[0]
        if isinstance(prediction.predictions, tuple)
        else prediction.predictions
    )
    probabilities = positive_probabilities(logits)
    threshold, _ = find_best_accuracy_threshold(probabilities, prediction.label_ids)
    selected_metrics = classification_metrics(probabilities, prediction.label_ids, threshold)

    trainer.model.config.decision_threshold = threshold
    best_model_dir = run_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    feature_extractor.save_pretrained(best_model_dir)
    write_json(best_model_dir / "threshold.json", {"threshold": threshold})

    best_epoch = None
    best_metric = trainer.state.best_metric
    if best_metric is not None:
        for log in trainer.state.log_history:
            if "eval_accuracy" in log and abs(float(log["eval_accuracy"]) - best_metric) < 1e-12:
                best_epoch = log.get("epoch")
                break

    summary = {
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "exported_best_model": str(best_model_dir),
        "best_epoch": best_epoch,
        "best_eval_accuracy": best_metric,
        "selected_threshold": threshold,
        "selected_test_metrics": selected_metrics,
        "num_train_utterances": len(train_items),
        "num_test_utterances": len(eval_items),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "label_mapping": {"119_responder": 0, "caller": 1},
    }
    write_json(run_dir / "training_summary.json", summary)
    LOGGER.info("Final training summary: %s", summary)
    LOGGER.info("Best model exported to %s", best_model_dir)
    return summary
