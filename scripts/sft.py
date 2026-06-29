#!/usr/bin/env python
"""Stage 1: Supervised Fine-Tuning (SFT).

Runs LoRA fine-tuning on the base model using the SFT dataset.
Logs VRAM usage to ensure we fit within 8GB.

Usage:  python scripts/sft.py --config configs/base.yaml --config configs/sft.yaml
"""
from __future__ import annotations

import argparse
import sys
import os

# allow running without `pip install -e .`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rlhf.config import add_config_args, config_from_args
from rlhf.stages.sft import main as run_sft


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    run_sft(cfg)


if __name__ == "__main__":
    main()
