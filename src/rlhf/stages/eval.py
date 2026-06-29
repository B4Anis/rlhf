"""Stage 4: Evaluation.

Generates responses from SFT, DPO, and GRPO models on a held-out set.
Scores them using the Reward Model to compute win-rates vs SFT.
"""
from __future__ import annotations

import gc
import os
import random

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification

from rlhf.data import cache_path, load_slice
from rlhf.logging_utils import get_logger
from rlhf.memory import gpu_mem, peak_mem, reset_peak
from rlhf.model_utils import load_base_model, load_tokenizer

log = get_logger("eval")


def format_prompts(ds, tok) -> list[str]:
    prompts = []
    for row in ds:
        prompt_msgs = row["chosen"][:-1]
        prompts.append(tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True))
    return prompts


def generate_responses(model, tok, prompts, cfg) -> list[str]:
    responses = []
    bs = int(cfg.eval.batch_size)
    max_new_tokens = int(cfg.eval.max_new_tokens)
    
    # We must ensure left-padding for batched generation
    original_padding_side = tok.padding_side
    tok.padding_side = "left"
    
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i+bs]
        inputs = tok(batch, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=max_new_tokens, 
                do_sample=bool(cfg.eval.do_sample),
                pad_token_id=tok.pad_token_id
            )
        batch_responses = tok.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        responses.extend(batch_responses)
        
    tok.padding_side = original_padding_side
    return responses


def score_responses(model, tok, prompts, responses, cfg) -> list[float]:
    scores = []
    bs = int(cfg.eval.batch_size)
    
    # RM evaluates right-padded sequences
    original_padding_side = tok.padding_side
    tok.padding_side = "right"
    
    for i in range(0, len(prompts), bs):
        batch_prompts = prompts[i:i+bs]
        batch_responses = responses[i:i+bs]
        texts = [p + c for p, c in zip(batch_prompts, batch_responses)]
        inputs = tok(
            texts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=int(cfg.train.max_seq_length)
        ).to(model.device)
        with torch.no_grad():
            batch_scores = model(**inputs).logits.squeeze(-1).tolist()
            if not isinstance(batch_scores, list):
                batch_scores = [batch_scores]
        scores.extend(batch_scores)
        
    tok.padding_side = original_padding_side
    return scores


def main(cfg) -> None:
    reset_peak()

    cache_dir = cache_path(cfg, "eval")
    ds = load_slice(cfg.datasets.eval, cache_dir=cache_dir)
    log.info(f"Loaded {len(ds)} eval samples.")
    
    tok = load_tokenizer(cfg)
    prompts = format_prompts(ds, tok)

    # ==========================================
    # PHASE 1: GENERATION
    # ==========================================
    gpu_mem("before generation load")
    log.info("Loading Base CausalLM for generation...")
    policy_model, _ = load_base_model(cfg, for_training=False)
    
    # Load all available adapters
    adapters = []
    policy_model = PeftModel.from_pretrained(policy_model, "outputs/sft", adapter_name="sft")
    adapters.append("sft")
    if os.path.exists("outputs/dpo"):
        policy_model.load_adapter("outputs/dpo", adapter_name="dpo")
        adapters.append("dpo")
    if os.path.exists("outputs/grpo"):
        policy_model.load_adapter("outputs/grpo", adapter_name="grpo")
        adapters.append("grpo")
        
    gpu_mem("after loading all adapters")

    generations = {}
    for adapter in adapters:
        log.info(f"Generating responses for {adapter.upper()}...")
        policy_model.set_adapter(adapter)
        generations[adapter] = generate_responses(policy_model, tok, prompts, cfg)

    # Free memory
    log.info("Unloading CausalLM to free VRAM...")
    del policy_model
    gc.collect()
    torch.cuda.empty_cache()
    gpu_mem("after unloading CausalLM")

    # ==========================================
    # PHASE 2: SCORING
    # ==========================================
    log.info("Loading Base SequenceClassification for RM scoring...")
    rm_model, _ = load_base_model(
        cfg, 
        for_training=False, 
        model_cls=AutoModelForSequenceClassification, 
        num_labels=1
    )
    if rm_model.config.pad_token_id is None:
        rm_model.config.pad_token_id = tok.pad_token_id
    rm_model = PeftModel.from_pretrained(rm_model, "outputs/reward")
    rm_model.eval()
    
    gpu_mem("after RM load")

    scores = {}
    for adapter in adapters:
        log.info(f"Scoring {adapter.upper()} generations...")
        scores[adapter] = score_responses(rm_model, tok, prompts, generations[adapter], cfg)

    del rm_model
    gc.collect()
    torch.cuda.empty_cache()

    # ==========================================
    # PHASE 3: RESULTS
    # ==========================================
    print("\n" + "="*50)
    print(f"EVALUATION RESULTS (N={len(prompts)})")
    print("="*50)
    
    for adapter in adapters:
        avg_score = sum(scores[adapter]) / len(scores[adapter])
        print(f"{adapter.upper()} Average Reward: {avg_score:.4f}")
        
        if adapter != "sft":
            wins = sum(1 for d, s in zip(scores[adapter], scores["sft"]) if d > s)
            win_rate = wins / len(prompts)
            print(f"Win-rate vs SFT: {win_rate:.1%} ({wins}/{len(prompts)})")
    
    print("\n=== Sample Generations ===")
    sample_indices = random.sample(range(len(prompts)), min(3, len(prompts)))
    for idx in sample_indices:
        print("\n[PROMPT]")
        # Strip chat template formatting for readability
        clean_prompt = prompts[idx].replace("<|im_start|>user\n", "").replace("<|im_end|>\n<|im_start|>assistant\n", "").strip()
        print(clean_prompt)
        for adapter in adapters:
            print(f"\n[{adapter.upper()}] (score: {scores[adapter][idx]:.2f})")
            print(generations[adapter][idx].strip())
    print("\n" + "="*50)

    peak_mem("Eval peak")
    log.info("Evaluation complete.")
