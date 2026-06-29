#!/usr/bin/env python
"""Stage 3b: Group Relative Policy Optimization (GRPO).

Trains the SFT model further on preference data using GRPO.
Loads both the policy model and the reward model into memory.

Usage:  python scripts/grpo.py --config configs/base.yaml --config configs/grpo.yaml
"""
from __future__ import annotations

import argparse
import sys
import os

# allow running without `pip install -e .`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rlhf.config import add_config_args, config_from_args
from rlhf.stages.grpo import main as run_grpo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    run_grpo(cfg)


if __name__ == "__main__":
    main()
