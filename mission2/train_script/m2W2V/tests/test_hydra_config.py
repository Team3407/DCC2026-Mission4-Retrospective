from pathlib import Path

from hydra import compose, initialize_config_dir


def test_train_config_composes() -> None:
    config_dir = Path(__file__).parents[1] / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir.resolve())):
        cfg = compose(config_name="train")

    assert cfg.data.train_split == "train"
    assert cfg.data.eval_split == "test"
    assert cfg.model.initialization == "sv_lmft"
    assert cfg.training.metric_for_best_model == "accuracy"


def test_full_finetune_a100_40gb_config_composes() -> None:
    config_dir = Path(__file__).parents[1] / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir.resolve())):
        cfg = compose(config_name="train_full_finetune_a100_40gb")

    assert cfg.model.freeze_backbone is False
    assert cfg.model.freeze_sv_frontend is False
    assert cfg.model.gradient_checkpointing is True
    assert cfg.training.gradient_checkpointing is True
    assert cfg.training.learning_rate == 1.0e-5
    assert cfg.training.per_device_train_batch_size == 8
    assert cfg.training.gradient_accumulation_steps == 8
    assert cfg.training.per_device_eval_batch_size == 64
    assert cfg.training.dataloader_num_workers == 2
