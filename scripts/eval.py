#!/usr/bin/env python
"""Stage 4: Evaluation.

Generates outputs from SFT, DPO, and GRPO models sequentially to fit in VRAM.
Scores all outputs using the Reward Model to compute win-rates.

Usage:  python scripts/eval.py --config configs/base.yaml --config configs/eval.yaml
"""
from __future__ import annotations

import argparse
import sys
import os

# allow running without `pip install -e .`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rlhf.config import add_config_args, config_from_args
from rlhf.stages.eval import main as run_eval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    run_eval(cfg)


if __name__ == "__main__":
    main()
