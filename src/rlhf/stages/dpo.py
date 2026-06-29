"""Stage 3: Preference Optimization (DPO)."""
from __future__ import annotations

import os

from datasets import Dataset
from trl import DPOConfig, DPOTrainer

from rlhf.data import cache_path, load_slice
from rlhf.logging_utils import get_logger
from rlhf.memory import gpu_mem, peak_mem, reset_peak
from rlhf.model_utils import load_base_model, load_tokenizer, load_peft_adapter

log = get_logger("dpo")


def format_dataset(ds: Dataset, tok) -> Dataset:
    """Format into prompt, chosen, and rejected columns for DPOTrainer."""
    def process(row):
        # Conversation up to the last message is the prompt
        prompt_msgs = row["chosen"][:-1]
        # The last message is the completion
        chosen_msg = row["chosen"][-1]["content"] + tok.eos_token
        rejected_msg = row["rejected"][-1]["content"] + tok.eos_token
        return {
            "prompt": tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True),
            "chosen": chosen_msg,
            "rejected": rejected_msg,
        }
    return ds.map(process, num_proc=1, desc="Formatting dataset")


def main(cfg) -> None:
    reset_peak()
    gpu_mem("before DPO load")

    # 1. Load Tokenizer & Model
    tok = load_tokenizer(cfg)
    model, compute_dtype = load_base_model(cfg, for_training=True)
    
    # 2. Attach the SFT LoRA adapter
    adapter_path = str(cfg.model.adapter_path)
    if not os.path.isdir(adapter_path):
        log.error(f"SFT adapter not found at {adapter_path}. Run Stage 1 (SFT) first.")
        return
        
    log.info(f"Loading SFT adapter from {adapter_path}")
    model = load_peft_adapter(model, adapter_path, is_trainable=True)
    
    gpu_mem("after DPO model load")

    # 3. Load and format dataset
    cache_dir = cache_path(cfg, "pref")
    if not os.path.isdir(cache_dir):
        log.warning("Dataset not found in cache. Run `make prefetch` first.")
    
    ds = load_slice(cfg.datasets.pref, cache_dir=cache_dir)
    log.info(f"Loaded {len(ds)} training samples.")
    ds = format_dataset(ds, tok)

    # 4. Configure Trainer
    out_dir = str(cfg.paths.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    training_args = DPOConfig(
        output_dir=out_dir,
        beta=float(cfg.dpo.beta),
        max_length=int(cfg.train.max_seq_length),
        max_prompt_length=int(cfg.train.max_seq_length) // 2,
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

    trainer = DPOTrainer(
        model=model,
        # TRL uses the adapter-disabled model as reference implicitly
        ref_model=None, 
        args=training_args,
        train_dataset=ds,
        tokenizer=tok,
    )

    # 5. Train
    log.info("Starting DPO training...")
    trainer.train()

    # 6. Save
    log.info(f"Saving DPO LoRA adapter to {out_dir}")
    trainer.save_model(out_dir)

    gpu_mem("after DPO train")
    peak_mem("DPO peak")
    log.info("DPO complete.")
