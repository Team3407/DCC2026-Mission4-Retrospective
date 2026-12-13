from __future__ import annotations

import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from m2w2v.training import run_training


@hydra.main(version_base="1.3", config_path="configs", config_name="train")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO)
    run_dir = Path(HydraConfig.get().runtime.output_dir).resolve()
    run_training(cfg, run_dir)


if __name__ == "__main__":
    main()
