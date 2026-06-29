"""Fast, GPU-free tests for the config layer. Run: pytest -q"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rlhf.config import DotDict, _coerce, _deep_merge, load_config  # noqa: E402


def test_dotdict_attribute_access():
    d = DotDict({"a": {"b": 1}})
    assert d.a.b == 1
    assert isinstance(d.a, dict)


def test_deep_merge_overlays_nested():
    base = {"train": {"bs": 1, "lr": 0.1}, "x": 1}
    over = {"train": {"lr": 0.2}, "y": 2}
    merged = _deep_merge(base, over)
    assert merged == {"train": {"bs": 1, "lr": 0.2}, "x": 1, "y": 2}


def test_coerce_types():
    assert _coerce("3") == 3
    assert _coerce("3.5") == 3.5
    assert _coerce("true") is True
    assert _coerce("none") is None
    assert _coerce("Qwen/Qwen2.5-0.5B-Instruct") == "Qwen/Qwen2.5-0.5B-Instruct"


def test_load_base_config_and_override():
    base = os.path.join(os.path.dirname(__file__), "..", "configs", "base.yaml")
    cfg = load_config(base, overrides=["datasets.sft.max_samples=8", "wandb.enabled=true"])
    assert cfg.model.name == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg.datasets.sft.max_samples == 8
    assert cfg.wandb.enabled is True
    assert cfg.quant.bnb_4bit_quant_type == "nf4"
