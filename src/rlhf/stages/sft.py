"""Stage 1: Supervised Fine-Tuning (SFT)."""
from __future__ import annotations

import os

from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from rlhf.data import cache_path, load_slice
from rlhf.logging_utils import get_logger
from rlhf.memory import gpu_mem, peak_mem, reset_peak
from rlhf.model_utils import attach_lora, load_base_model, load_tokenizer

log = get_logger("sft")


def format_dataset(ds: Dataset, tok) -> Dataset:
    """Format messages using the model's chat template."""
    def process(row):
        text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        return {"text": text}
    return ds.map(process, num_proc=1, desc="Formatting dataset")


def main(cfg) -> None:
    reset_peak()
    gpu_mem("before SFT load")

    # 1. Load Tokenizer & Model
    tok = load_tokenizer(cfg)
    model, compute_dtype = load_base_model(cfg, for_training=True)
    model = attach_lora(model, cfg)
    
    gpu_mem("after SFT model load")

    # 2. Load and format dataset
    cache_dir = cache_path(cfg, "sft")
    if not os.path.isdir(cache_dir):
        log.warning("Dataset not found in cache. Run `make prefetch` first to stream it locally.")
    
    ds = load_slice(cfg.datasets.sft, cache_dir=cache_dir)
    log.info(f"Loaded {len(ds)} training samples.")
    ds = format_dataset(ds, tok)

    # 3. Configure Trainer
    out_dir = str(cfg.paths.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    training_args = SFTConfig(
        output_dir=out_dir,
        dataset_text_field="text",
        max_seq_length=int(cfg.train.max_seq_length),
        per_device_train_batch_size=int(cfg.train.per_device_batch_size),
        gradient_accumulation_steps=int(cfg.train.gradient_accumulation_steps),
        gradient_checkpointing=bool(cfg.train.gradient_checkpointing),
        learning_rate=float(cfg.train.learning_rate),
        num_train_epochs=int(cfg.train.num_train_epochs),
        lr_scheduler_type=str(cfg.train.lr_scheduler_type),
        warmup_ratio=float(cfg.train.warmup_ratio),
        logging_steps=int(cfg.train.logging_steps),
        save_strategy=str(cfg.train.save_strategy),
        bf16=bool(compute_dtype == "torch.bfloat16" or str(cfg.train.bf16).lower() == "true"),
        fp16=bool(compute_dtype == "torch.float16"),
        report_to="wandb" if cfg.wandb.enabled else "none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        tokenizer=tok,
    )

    # 4. Train
    log.info("Starting SFT training...")
    trainer.train()

    # 5. Save
    log.info(f"Saving LoRA adapter to {out_dir}")
    trainer.save_model(out_dir)

    gpu_mem("after SFT train")
    peak_mem("SFT peak")
    log.info("SFT complete.")
