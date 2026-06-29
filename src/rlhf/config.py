"""Tiny config system: YAML files + dot-access + `--set a.b=c` overrides.

Deliberately dependency-free (just pyyaml) and small. Load order, last wins:
    base.yaml  ->  stage overlay(s)  ->  --set CLI overrides
"""
from __future__ import annotations

import argparse
import copy
from typing import Any, Iterable

import yaml


class DotDict(dict):
    """dict that also supports attribute access, recursively."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return DotDict(value) if isinstance(value, dict) else value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for key, value in b.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _coerce(text: str) -> Any:
    """Best-effort string -> int/float/bool/None, else leave as string."""
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _set_path(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    cur[keys[-1]] = value


def load_config(paths: str | Iterable[str], overrides: Iterable[str] | None = None) -> DotDict:
    if isinstance(paths, str):
        paths = [paths]
    cfg: dict = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects key=value, got: {item!r}")
        _set_path(cfg, key.strip(), _coerce(raw.strip()))
    return DotDict(cfg)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Wire up the standard --config / --set flags on a script's parser."""
    parser.add_argument(
        "--config",
        action="append",
        default=["configs/base.yaml"],
        help="YAML config file(s); repeatable, later files overlay earlier ones.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="overrides",
        metavar="key.path=value",
        help="Override a config value, e.g. --set datasets.sft.max_samples=128",
    )


def config_from_args(args: argparse.Namespace) -> DotDict:
    return load_config(args.config, args.overrides)
