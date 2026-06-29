#!/usr/bin/env python
"""Stage 3: Preference Optimization (DPO).

Trains the SFT model further on preference data using Direct Preference Optimization.
Logs VRAM usage to ensure we fit within 8GB.

Usage:  python scripts/dpo.py --config configs/base.yaml --config configs/dpo.yaml
"""
from __future__ import annotations

import argparse
import sys
import os

# allow running without `pip install -e .`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rlhf.config import add_config_args, config_from_args
from rlhf.stages.dpo import main as run_dpo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    run_dpo(cfg)


if __name__ == "__main__":
    main()
