"""Console logging + an optional, flag-gated Weights & Biases wrapper."""
from __future__ import annotations

import logging
import os
from typing import Any

_CONFIGURED = False


def get_logger(name: str = "rlhf") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        _CONFIGURED = True
    return logging.getLogger(name)


def init_wandb(cfg: Any, run_name: str | None = None, config_dict: dict | None = None):
    """Init W&B if cfg.wandb.enabled, else disable it cleanly. Returns run or None.

    cfg.wandb.mode ("offline"/"online") lets the whole pipeline run with no network.
    """
    if not bool(cfg.wandb.enabled):
        os.environ["WANDB_DISABLED"] = "true"
        return None
    import wandb  # imported lazily so the dep is only needed when enabled

    os.environ["WANDB_MODE"] = str(cfg.wandb.mode)
    return wandb.init(project=str(cfg.wandb.project), name=run_name, config=config_dict)
