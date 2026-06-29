"""Model loading for an 8GB GPU: 4-bit NF4 base + LoRA + dtype detection.

All stages call these helpers so the VRAM tactics live in exactly one place.
"""
from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def detect_dtype(prefer_bf16: bool = True) -> torch.dtype:
    """bf16 on Ada (RTX 4060 supports it), else fp16."""
    if prefer_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def resolve_dtype(value: Any) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    if value in (None, "auto"):
        return detect_dtype(prefer_bf16=True)
    key = str(value).lower()
    if key in _DTYPES:
        return _DTYPES[key]
    raise ValueError(f"unknown dtype: {value!r}")


def make_bnb_config(cfg: Any) -> tuple[BitsAndBytesConfig, torch.dtype]:
    compute = resolve_dtype(cfg.quant.bnb_4bit_compute_dtype)
    bnb = BitsAndBytesConfig(
        load_in_4bit=bool(cfg.quant.load_in_4bit),
        bnb_4bit_quant_type=str(cfg.quant.bnb_4bit_quant_type),
        bnb_4bit_use_double_quant=bool(cfg.quant.bnb_4bit_use_double_quant),
        bnb_4bit_compute_dtype=compute,
    )
    return bnb, compute


def load_tokenizer(cfg: Any):
    tok = AutoTokenizer.from_pretrained(
        cfg.model.name, trust_remote_code=bool(cfg.model.trust_remote_code)
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(cfg: Any, for_training: bool = True, model_cls=AutoModelForCausalLM, **kwargs):
    """Load the base model in 4-bit on GPU 0. Returns (model, compute_dtype)."""
    bnb, compute = make_bnb_config(cfg)
    model = model_cls.from_pretrained(
        cfg.model.name,
        quantization_config=bnb,
        device_map={"": 0},
        torch_dtype=compute,
        attn_implementation="sdpa",  # no flash-attn dependency; fine at seq_len 512
        trust_remote_code=bool(cfg.model.trust_remote_code),
        **kwargs
    )
    # KV cache is incompatible with gradient checkpointing; disable while training.
    gc_on = bool(cfg.train.gradient_checkpointing)
    model.config.use_cache = not (for_training and gc_on)
    return model, compute


def attach_lora(model, cfg: Any, task_type: str = "CAUSAL_LM"):
    """Prepare a k-bit model and wrap it with LoRA adapters (training stages)."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=bool(cfg.train.gradient_checkpointing)
    )
    lora_cfg = LoraConfig(
        r=int(cfg.lora.r),
        lora_alpha=int(cfg.lora.alpha),
        lora_dropout=float(cfg.lora.dropout),
        target_modules=list(cfg.lora.target_modules),
        bias="none",
        task_type=task_type,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def load_peft_adapter(model, adapter_path: str, is_trainable: bool = True):
    """Load an existing LoRA adapter onto the base model."""
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter_path, is_trainable=is_trainable)
    if is_trainable:
        model.print_trainable_parameters()
    return model
