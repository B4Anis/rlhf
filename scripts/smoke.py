#!/usr/bin/env python
"""Stage 0 smoke test: load the base model in 4-bit, generate, report VRAM.

This proves the WSL2 + CUDA + bitsandbytes + transformers stack works end to end
on the 4060 before we train anything. Prints VRAM headroom so you can see how
much room the 0.5B base leaves for activations.

Usage:  python scripts/smoke.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch  # noqa: E402

from rlhf.config import add_config_args, config_from_args  # noqa: E402
from rlhf.logging_utils import get_logger  # noqa: E402
from rlhf.memory import gpu_mem, peak_mem, reset_peak  # noqa: E402
from rlhf.model_utils import load_base_model, load_tokenizer  # noqa: E402

log = get_logger("smoke")

PROMPT = "In one sentence, what is reinforcement learning from human feedback?"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()
    cfg = config_from_args(args)

    print("=== environment ===")
    print("torch          ", torch.__version__)
    print("cuda runtime   ", torch.version.cuda)
    print("cuda available ", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device         ", torch.cuda.get_device_name(0))
        print("bf16 supported ", torch.cuda.is_bf16_supported())
    print()

    if not torch.cuda.is_available():
        log.error("CUDA not visible to torch — check the cu124 wheel install / WSL GPU passthrough.")
        sys.exit(1)

    reset_peak()
    gpu_mem("before load")

    tok = load_tokenizer(cfg)
    model, compute = load_base_model(cfg, for_training=False)
    log.info("loaded %s in 4-bit, compute dtype=%s", cfg.model.name, compute)
    gpu_mem("after load")

    messages = [{"role": "user", "content": PROMPT}]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    text = tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)

    gpu_mem("after generate")
    peak_mem("peak")

    print("\n=== generation ===")
    print("prompt:", PROMPT)
    print("output:", text.strip())

    total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)
    print(f"\nheadroom: ~{total - reserved:.2f} GiB free of {total:.2f} GiB after a 4-bit load + generate.")
    print("smoke test OK.")


if __name__ == "__main__":
    main()
