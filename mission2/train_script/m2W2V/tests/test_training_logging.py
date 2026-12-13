import logging

from transformers import TrainingArguments
from transformers.trainer_callback import TrainerControl, TrainerState

from m2w2v.training import HydraTrainerLoggingCallback


def test_trainer_metrics_are_forwarded_to_hydra_logger(
    tmp_path,
    caplog,
) -> None:
    callback = HydraTrainerLoggingCallback()
    state = TrainerState(is_world_process_zero=True)
    logs = {
        "loss": 0.6963,
        "grad_norm": 1.412,
        "learning_rate": 4.3e-7,
        "epoch": 0.0,
        "eval_accuracy": 0.72,
        "total_flos": 123,
    }

    with caplog.at_level(logging.INFO, logger="m2w2v.training"):
        callback.on_log(
            TrainingArguments(output_dir=str(tmp_path)),
            state,
            TrainerControl(),
            logs,
        )

    assert "Trainer metrics:" in caplog.text
    assert "'loss': 0.6963" in caplog.text
    assert "'grad_norm': 1.412" in caplog.text
    assert "'eval_accuracy': 0.72" in caplog.text
    assert "total_flos" not in caplog.text
