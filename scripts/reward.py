#!/usr/bin/env python
"""Stage 2: Reward Model Training.

Trains a sequence classification LoRA model on preference data (chosen/rejected pairs).
Logs VRAM usage to ensure we fit within 8GB.

Usage:  python scripts/reward.py --config configs/base.yaml --config configs/reward.yaml
"""
from __future__ import annotations

import argparse
import sys
import os

# allow running without `pip install -e .`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rlhf.config import add_config_args, config_from_args
from rlhf.stages.reward import main as run_reward


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    run_reward(cfg)


if __name__ == "__main__":
    main()
