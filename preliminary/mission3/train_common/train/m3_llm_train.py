"""Train Qwen3 QLoRA on all 29,200 M3 fit calls.

Optional ``llm.pos_weight_thresholds`` reads per-class thresholds from JSON and
converts them into BCE weights using ``(1 - t) / t``.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from hydra import main as hydra_main
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.m3_config import nested, resolve_path  # noqa: E402
from models.m3_data import CallsDataset, load_calls, threshold_pos_weight  # noqa: E402
from models.m3_llm import collate_calls, load_classifier, load_tokenizer  # noqa: E402


def validate_training_coverage(batch_size: int, accumulation_steps: int) -> None:
    """배치 크기와 그래디언트 누적 단계 수가 양수인지 확인한다.

    호출부는 배치를 버리지 않으며 마지막 부분 누적도 옵티마이저 단계에 반영한다.
    """
    if batch_size < 1 or accumulation_steps < 1:
        raise ValueError("batch size and accumulation steps must be positive")


@hydra_main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """설정에 따라 Qwen3 QLoRA를 전체 fit 호출로 학습하고 체크포인트와 이력을 저장한다.

    학습에는 fit 분할만 사용하며, 선택 설정으로 증상별 양성 가중치를 적용할 수 있다.
    해석된 설정, 에폭별 체크포인트, 학습 이력을 실행 디렉터리에 기록한다.
    """
    seed = int(nested(cfg, "seed", default=0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    data_path = resolve_path(nested(cfg, "paths", "data"))
    frame = load_calls(data_path)
    fit = frame[frame["fold"].eq("fit")].reset_index(drop=True)
    if len(fit) != 29200:
        raise ValueError(f"LLM training requires all 29,200 fit calls, found {len(fit)}")

    name = str(nested(cfg, "llm", "name"))
    tag = str(nested(cfg, "llm", "tag"))
    max_length = int(nested(cfg, "llm", "max_length"))
    batch_size = int(nested(cfg, "llm", "batch_size"))
    accumulation = int(nested(cfg, "llm", "gradient_accumulation_steps"))
    epochs = int(nested(cfg, "llm", "num_train_epochs"))
    learning_rate = float(nested(cfg, "llm", "learning_rate"))
    weight_decay = float(nested(cfg, "llm", "weight_decay"))
    warmup_ratio = float(nested(cfg, "llm", "warmup_ratio"))
    max_grad_norm = float(nested(cfg, "llm", "max_grad_norm"))
    if epochs < 1 or max_length < 2 or not 0 <= warmup_ratio < 1:
        raise ValueError("invalid LLM epochs, max length, or warmup ratio")
    validate_training_coverage(batch_size, accumulation)

    tokenizer = load_tokenizer(name)
    loader = DataLoader(
        CallsDataset(fit), batch_size=batch_size, shuffle=True,
        drop_last=False, num_workers=0, pin_memory=True,
        collate_fn=collate_calls(tokenizer, max_length),
    )
    model = load_classifier(
        name, tokenizer,
        lora_rank=int(nested(cfg, "llm", "lora_rank")),
        lora_alpha=int(nested(cfg, "llm", "lora_alpha")),
        lora_dropout=float(nested(cfg, "llm", "lora_dropout")),
    )
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    steps_per_epoch = (len(loader) + accumulation - 1) // accumulation
    total_steps = steps_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * warmup_ratio), total_steps,
    )
    pos_weight_thresholds = nested(cfg, "llm", "pos_weight_thresholds", default=None)
    if pos_weight_thresholds is not None:
        pos_weight_thresholds = str(resolve_path(pos_weight_thresholds))
        pos_weight = torch.as_tensor(
            threshold_pos_weight(pos_weight_thresholds), dtype=torch.float32, device="cuda",
        )
    else:
        pos_weight = None
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    run_dir = resolve_path(nested(cfg, "paths", "run_root")) / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8",
    )
    print(
        f"LLM train fit={len(fit)} test_seen=0 name={name} epochs={epochs} "
        f"batch={batch_size} accum={accumulation} steps={total_steps} "
        f"trainable={sum(p.numel() for p in trainable)}",
        flush=True,
    )
    print(
        f"pos_weight_thresholds={pos_weight_thresholds} "
        f"pos_weight={pos_weight.tolist() if pos_weight is not None else None}",
        flush=True,
    )

    history: list[dict[str, float | int | str]] = []
    optimizer.zero_grad(set_to_none=True)
    started = time.time()
    global_step = 0
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        interval_loss = 0.0
        interval_batches = 0
        for batch_index, batch in enumerate(loader, 1):
            labels = batch.pop("labels").to("cuda", non_blocking=True)
            inputs = {key: value.to("cuda", non_blocking=True) for key, value in batch.items()}
            logits = model(**inputs).logits.float()
            loss = criterion(logits, labels)
            (loss / accumulation).backward()
            value = float(loss.detach().cpu())
            epoch_loss += value
            interval_loss += value
            interval_batches += 1
            if batch_index % accumulation == 0 or batch_index == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 250 == 0:
                    print(
                        f"epoch={epoch} step={global_step}/{total_steps} "
                        f"recent_loss={interval_loss / interval_batches:.6f}",
                        flush=True,
                    )
                    interval_loss = 0.0
                    interval_batches = 0

        checkpoint = run_dir / "checkpoints" / f"epoch_{epoch:03d}"
        checkpoint.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint, safe_serialization=True)
        record = {
            "epoch": epoch,
            "train_loss": epoch_loss / len(loader),
            "checkpoint": str(checkpoint),
            "elapsed_sec": time.time() - started,
        }
        history.append(record)
        (run_dir / "train_history.json").write_text(
            json.dumps({"fit_rows": len(fit),
                        "pos_weight": pos_weight.tolist() if pos_weight is not None else None,
                        "pos_weight_thresholds": pos_weight_thresholds,
                        "history": history}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"LLM epoch {epoch}/{epochs} train_loss={record['train_loss']:.6f} checkpoint={checkpoint}", flush=True)


if __name__ == "__main__":
    main()
