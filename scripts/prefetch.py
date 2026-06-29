#!/usr/bin/env python
"""Download everything the pipeline needs, once, respecting a slow connection.

  - the base model + tokenizer (full weights cached; 4-bit happens at load time)
  - each configured dataset, STREAMED to the first max_samples rows and saved
    to disk (data_cache/<key>) so later stages never hit the network again.

Usage:  python scripts/prefetch.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

# allow running without `pip install -e .`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rlhf.config import add_config_args, config_from_args  # noqa: E402
from rlhf.data import cache_path, load_slice  # noqa: E402
from rlhf.logging_utils import get_logger  # noqa: E402

log = get_logger("prefetch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument(
        "--model-only", action="store_true", help="fetch the model but skip datasets"
    )
    args = parser.parse_args()
    cfg = config_from_args(args)

    # 1) model + tokenizer files into the HF cache (no GPU load here)
    from huggingface_hub import snapshot_download

    log.info("fetching model snapshot: %s", cfg.model.name)
    path = snapshot_download(repo_id=str(cfg.model.name))
    log.info("model cached at %s", path)

    if args.model_only:
        return

    # 2) streamed dataset slices -> data_cache/<key>
    for key in cfg.datasets.keys():
        spec = cfg.datasets[key]
        dest = cache_path(cfg, key)
        if os.path.isdir(dest):
            log.info("[%s] already cached at %s, skipping", key, dest)
            continue
        log.info(
            "[%s] streaming first %s rows from %s:%s",
            key, spec["max_samples"], spec["name"], spec["split"],
        )
        ds = load_slice(spec, cache_dir=dest)
        log.info("[%s] saved %d rows -> %s", key, len(ds), dest)

    log.info("prefetch complete.")


if __name__ == "__main__":
    main()
