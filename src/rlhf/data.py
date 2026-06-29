"""Dataset loading with a slow connection in mind (condition 2).

The default path *streams* the dataset and takes only the first N rows, so we
never download the full corpus (UltraChat is 200k rows of sharded parquet). The
small slice is then saved to disk once and reused by later stage runs.

We avoid `load_dataset(split="train[:N]")` on purpose: that form still downloads
every shard before slicing.
"""
from __future__ import annotations

import os
from itertools import islice
from typing import Any

from datasets import Dataset, load_dataset, load_from_disk


def _materialize_stream(name: str, split: str, n: int) -> Dataset:
    stream = load_dataset(name, split=split, streaming=True)
    rows = list(islice(stream, n))
    if not rows:
        raise RuntimeError(f"streamed 0 rows from {name}:{split}")
    return Dataset.from_list(rows)


def load_slice(spec: Any, cache_dir: str | None = None) -> Dataset:
    """Return a small in-memory Dataset for a `datasets.<key>` config block.

    spec needs: name, split, max_samples, and optionally streaming (default True).
    If cache_dir already exists, load from disk and skip the network entirely.
    """
    if cache_dir and os.path.isdir(cache_dir):
        return load_from_disk(cache_dir)

    # subscript access so this works whether spec is a plain dict or a DotDict
    name = str(spec["name"])
    split = str(spec["split"])
    n = int(spec["max_samples"])
    streaming = bool(spec.get("streaming", True))
    if streaming:
        ds = _materialize_stream(name, split, n)
    else:
        # explicit opt-out; still bounded, but downloads shards
        ds = load_dataset(name, split=f"{split}[:{n}]")

    if cache_dir:
        os.makedirs(os.path.dirname(cache_dir) or ".", exist_ok=True)
        ds.save_to_disk(cache_dir)
    return ds


def cache_path(cfg: Any, key: str) -> str:
    """Where a streamed slice for datasets.<key> is cached on disk."""
    return os.path.join(str(cfg.paths.data_cache), key)
