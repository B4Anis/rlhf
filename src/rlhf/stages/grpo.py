"""Stage 3b: Group Relative Policy Optimization (GRPO)."""
from __future__ import annotations

import os

import torch
from datasets import Dataset
from transformers import AutoModelForSequenceClassification
from trl import GRPOConfig, GRPOTrainer

from rlhf.data import cache_path, load_slice
from rlhf.logging_utils import get_logger
from rlhf.memory import gpu_mem, peak_mem, reset_peak
from rlhf.model_utils import load_base_model, load_tokenizer, load_peft_adapter

log = get_logger("grpo")


def format_dataset(ds: Dataset, tok) -> Dataset:
    """Format into a prompt column for GRPOTrainer."""
    def process(row):
        prompt_msgs = row["chosen"][:-1]
        return {
            "prompt": tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True),
        }
    return ds.map(process, num_proc=1, desc="Formatting dataset")


def main(cfg) -> None:
    reset_peak()
    gpu_mem("before GRPO load")

    # 1. Load Tokenizer & Policy Model
    tok = load_tokenizer(cfg)
    policy_model, compute_dtype = load_base_model(cfg, for_training=True)
    
    # Attach SFT LoRA adapter
    sft_adapter_path = str(cfg.model.adapter_path)
    if not os.path.isdir(sft_adapter_path):
        log.error(f"SFT adapter not found at {sft_adapter_path}.")
        return
    log.info(f"Loading SFT adapter (Policy) from {sft_adapter_path}")
    policy_model = load_peft_adapter(policy_model, sft_adapter_path, is_trainable=True)

    gpu_mem("after policy load")

    # 2. Load Reward Model
    rm_adapter_path = str(cfg.reward_model.adapter_path)
    if not os.path.isdir(rm_adapter_path):
        log.error(f"Reward adapter not found at {rm_adapter_path}.")
        return
    log.info("Loading base model for Reward Model...")
    rm_model, _ = load_base_model(
        cfg, 
        for_training=False, 
        model_cls=AutoModelForSequenceClassification, 
        num_labels=1
    )
    if rm_model.config.pad_token_id is None:
        rm_model.config.pad_token_id = tok.pad_token_id
        
    log.info(f"Loading Reward adapter from {rm_adapter_path}")
    rm_model = load_peft_adapter(rm_model, rm_adapter_path, is_trainable=False)
    rm_model.eval()

    gpu_mem("after RM load")

    # 3. Define Reward Function
    def reward_fn(prompts: list[str], completions: list[str], **kwargs) -> list[float]:
        # GRPO provides the prompt and the completion. Combining them matches the RM training format.
        texts = [p + c for p, c in zip(prompts, completions)]
        
        # Tokenize and run through RM
        inputs = tok(
            texts, 
            return_tensors="pt", 
            max_length=int(cfg.train.max_seq_length), 
            truncation=True, 
            padding=True
        ).to(rm_model.device)
        
        with torch.no_grad():
            scores = rm_model(**inputs).logits.squeeze(-1).tolist()
            
        # Ensure we always return a list of floats, even for batch_size=1
        if not isinstance(scores, list):
            scores = [scores]
        return scores

    # 4. Load and format dataset
    cache_dir = cache_path(cfg, "pref")
    if not os.path.isdir(cache_dir):
        log.warning("Dataset not found in cache. Run `make prefetch` first.")
    
    ds = load_slice(cfg.datasets.pref, cache_dir=cache_dir)
    log.info(f"Loaded {len(ds)} training samples.")
    ds = format_dataset(ds, tok)

    # 5. Configure Trainer
    out_dir = str(cfg.paths.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    training_args = GRPOConfig(
        output_dir=out_dir,
        num_generations=int(cfg.grpo.num_generations),
        beta=float(cfg.grpo.beta),
        max_prompt_length=int(cfg.train.max_prompt_length),
        max_completion_length=int(cfg.train.max_completion_length),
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

    trainer = GRPOTrainer(
        model=policy_model,
        reward_funcs=[reward_fn],
        args=training_args,
        train_dataset=ds,
    )

    # 6. Train
    log.info("Starting GRPO training...")
    trainer.train()

    # 7. Save
    log.info(f"Saving GRPO LoRA adapter to {out_dir}")
    trainer.save_model(out_dir)

    gpu_mem("after GRPO train")
    peak_mem("GRPO peak")
    log.info("GRPO complete.")
