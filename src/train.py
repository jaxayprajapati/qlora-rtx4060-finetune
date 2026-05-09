"""
QLoRA Finetuning for RTX 4060 (8 GB VRAM).
"""
# Fix Windows CUDA initialization
from datasets import Dataset
Dataset.from_list([])

import os
import sys
import json
import math
import yaml
import argparse
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from functools import partial

# Unbuffered output
print = partial(print, flush=True)

import torch
from datasets import Dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    set_seed,
)

# peft deferred to apply_lora to avoid CUDA init conflict on Windows
# Prompt templates


PROMPT_TEMPLATES = {
    "mistral_instruct": {
        "with_input": (
            "<s>[INST] {instruction}\n\nContext:\n{input} [/INST] {output}</s>"
        ),
        "no_input": (
            "<s>[INST] {instruction} [/INST] {output}</s>"
        ),
        "inference_with_input": (
            "<s>[INST] {instruction}\n\nContext:\n{input} [/INST]"
        ),
        "inference_no_input": (
            "<s>[INST] {instruction} [/INST]"
        ),
    },
    "alpaca": {
        "with_input": (
            "Below is an instruction that describes a task, paired with an input that provides "
            "further context. Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}"
        ),
        "no_input": (
            "Below is an instruction that describes a task. Write a response that appropriately "
            "completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n{output}"
        ),
        "inference_with_input": (
            "Below is an instruction that describes a task, paired with an input that provides "
            "further context. Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
        ),
        "inference_no_input": (
            "Below is an instruction that describes a task. Write a response that appropriately "
            "completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n"
        ),
    },
    "chatml": {
        "with_input": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{instruction}\n\n{input}<|im_end|>\n"
            "<|im_start|>assistant\n{output}<|im_end|>"
        ),
        "no_input": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{instruction}<|im_end|>\n"
            "<|im_start|>assistant\n{output}<|im_end|>"
        ),
        "inference_with_input": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{instruction}\n\n{input}<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        "inference_no_input": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{instruction}<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
    },
}


def build_prompt(
    instruction: str,
    output: str = "",
    context: str = "",
    template_name: str = "mistral_instruct",
    inference: bool = False,
) -> str:
    template = PROMPT_TEMPLATES[template_name]
    ctx = context.strip()
    instr = instruction.strip()
    out = output.strip()

    if inference:
        key = "inference_with_input" if ctx else "inference_no_input"
        return template[key].format(instruction=instr, input=ctx)
    else:
        key = "with_input" if ctx else "no_input"
        return template[key].format(instruction=instr, input=ctx, output=out)


# Config loader

def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    if args.model:
        cfg["model"]["name"] = args.model
    if args.epochs:
        cfg["training"]["num_train_epochs"] = args.epochs
    if args.rank:
        cfg["lora"]["r"] = args.rank
        cfg["lora"]["alpha"] = args.rank * 2
    if args.lr:
        cfg["training"]["learning_rate"] = args.lr
    if args.batch:
        cfg["training"]["per_device_train_batch_size"] = args.batch
    if args.output:
        cfg["training"]["output_dir"] = args.output
    if args.no_4bit:
        cfg["quantization"]["enabled"] = False
    return cfg


def load_json_dataset(path: str) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Normalise — ensure 'input' key always exists
    for item in data:
        item.setdefault("input", "")
    print(f"  [data] Loaded {len(data)} examples from {path}", flush=True)
    return Dataset.from_list(data)


def tokenize_dataset(
    dataset: Dataset,
    tokenizer,
    max_seq_length: int,
    template_name: str,
) -> Dataset:
    """
    Tokenize examples and mask the prompt (instruction) portion from the loss.
    Only response tokens contribute to the cross-entropy loss.
    """

    def tokenize_fn(examples):
        all_input_ids, all_attention_masks, all_labels = [], [], []

        for instruction, context, output in zip(
            examples["instruction"],
            examples["input"],
            examples["output"],
        ):
            # Full training prompt (instruction + response)
            full_text = build_prompt(
                instruction, output, context, template_name, inference=False
            )

            # Prompt-only text (to determine where response starts)
            prompt_only = build_prompt(
                instruction, "", context, template_name, inference=True
            )

            tok_full = tokenizer(
                full_text,
                max_length=max_seq_length,
                truncation=True,
                padding=False,
                add_special_tokens=False,
            )
            tok_prompt = tokenizer(
                prompt_only,
                max_length=max_seq_length,
                truncation=True,
                padding=False,
                add_special_tokens=False,
            )

            input_ids = tok_full["input_ids"]
            prompt_len = len(tok_prompt["input_ids"])

            # Build labels: mask prompt tokens with -100
            labels = (
                [-100] * prompt_len
                + input_ids[prompt_len:]
            )
            labels = labels[:max_seq_length]
            input_ids = input_ids[:max_seq_length]

            all_input_ids.append(input_ids)
            all_attention_masks.append([1] * len(input_ids))
            all_labels.append(labels)

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_masks,
            "labels": all_labels,
        }

    cols = dataset.column_names
    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=cols,
        desc="Tokenizing",
    )

    # Remove examples where ALL labels are masked (pure prompt, no response)
    def has_response(example):
        return any(l != -100 for l in example["labels"])

    tokenized = tokenized.filter(has_response, desc="Filtering empty responses")
    print(f"  [data] {len(tokenized)} examples after filtering", flush=True)
    return tokenized


def load_base_model(cfg: dict):
    model_cfg = cfg["model"]
    q_cfg = cfg["quantization"]
    model_name = model_cfg["name"]

    print(f"\n[model] Loading: {model_name}", flush=True)

    if q_cfg["enabled"]:
        compute_dtype = getattr(torch, q_cfg["bnb_4bit_compute_dtype"])
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q_cfg["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=q_cfg["bnb_4bit_use_double_quant"],
        )
        print(f"[model] 4-bit NF4 quantization enabled (QLoRA mode)")
    else:
        bnb_config = None
        print(f"[model] Loading in full precision (no quantization)")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        torch_dtype=torch.float16 if not q_cfg["enabled"] else None,
    )

    model.config.use_cache = False
    model.config.pretraining_tp = model_cfg.get("pretraining_tp", 1)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[model] Total parameters: {total_params / 1e9:.2f}B")

    if torch.cuda.is_available():
        mem_gb = torch.cuda.memory_allocated() / 1e9
        print(f"[model] VRAM after loading: {mem_gb:.2f} GB")

    return model


def apply_lora(model, cfg: dict):
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    lora_cfg = cfg["lora"]
    q_cfg = cfg["quantization"]

    if q_cfg["enabled"]:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg["training"].get("gradient_checkpointing", True),
        )

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["dropout"],
        bias=lora_cfg["bias"],
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, peft_config)

    trainable, total = 0, 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()

    print(f"\n[lora] Rank:              {lora_cfg['r']}")
    print(f"[lora] Alpha:             {lora_cfg['alpha']}")
    print(f"[lora] Target modules:    {lora_cfg['target_modules']}")
    print(f"[lora] Trainable params:  {trainable:,} ({100 * trainable / total:.3f}%)")
    print(f"[lora] Frozen params:     {total - trainable:,}")

    return model


def compute_metrics_factory(tokenizer):
    """Return a compute_metrics function for perplexity tracking."""
    import numpy as np

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        # Shift for causal LM
        shift_logits = logits[..., :-1, :].reshape(-1, logits.shape[-1])
        shift_labels = labels[..., 1:].reshape(-1)
        # Mask padding
        mask = shift_labels != -100
        if mask.sum() == 0:
            return {"perplexity": float("inf")}
        loss = torch.nn.functional.cross_entropy(
            torch.tensor(shift_logits[mask], dtype=torch.float32),
            torch.tensor(shift_labels[mask], dtype=torch.long),
        )
        return {"perplexity": round(math.exp(loss.item()), 4)}

    return compute_metrics


def run_training(cfg: dict):
    print("\n[run_training] Starting...", flush=True)
    set_seed(cfg["training"].get("seed", 42))

    t_cfg = cfg["training"]
    d_cfg = cfg["data"]
    p_cfg = cfg["prompt"]

    # Tokenizer
    print(f"\n[tokenizer] Loading from: {cfg['model']['name']}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["name"],
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(f"[tokenizer] Vocab size: {tokenizer.vocab_size:,}")

    # Datasets
    print("\n[data] Loading datasets...", flush=True)
    train_raw = load_json_dataset(d_cfg["train_path"])

    val_path = d_cfg.get("val_path", "")
    val_path_resolved = Path(val_path) if val_path else Path("")
    print(f"  [data] Val path: '{val_path}' -- exists: {val_path_resolved.exists()}", flush=True)

    if val_path and val_path_resolved.exists():
        val_raw = load_json_dataset(val_path)
    else:
        print(f"  [data] Val file not found -- splitting 10% from train", flush=True)
        split = train_raw.train_test_split(
            test_size=d_cfg.get("val_split", 0.1), seed=42
        )
        train_raw, val_raw = split["train"], split["test"]

    template = p_cfg.get("template", "mistral_instruct")
    max_len = d_cfg.get("max_seq_length", 1024)

    print(f"  [data] Tokenizing train set...", flush=True)
    train_ds = tokenize_dataset(train_raw, tokenizer, max_len, template)
    print(f"  [data] Tokenizing val set...", flush=True)
    val_ds   = tokenize_dataset(val_raw,   tokenizer, max_len, template)

    print(f"[data] Train: {len(train_ds)} | Val: {len(val_ds)}", flush=True)

    # Model
    model = load_base_model(cfg)
    model = apply_lora(model, cfg)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=t_cfg["output_dir"],
        num_train_epochs=t_cfg["num_train_epochs"],
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=t_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        gradient_checkpointing=t_cfg.get("gradient_checkpointing", True),
        learning_rate=t_cfg["learning_rate"],
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        warmup_ratio=t_cfg["warmup_ratio"],
        weight_decay=t_cfg["weight_decay"],
        max_grad_norm=t_cfg.get("max_grad_norm", 1.0),
        fp16=t_cfg.get("fp16", True),
        bf16=t_cfg.get("bf16", False),
        optim=t_cfg.get("optim", "paged_adamw_32bit"),
        dataloader_num_workers=t_cfg.get("dataloader_num_workers", 2),
        group_by_length=t_cfg.get("group_by_length", True),
        logging_steps=t_cfg.get("logging_steps", 5),
        evaluation_strategy=t_cfg.get("evaluation_strategy", "epoch"),
        save_strategy=t_cfg.get("save_strategy", "epoch"),
        save_total_limit=t_cfg.get("save_total_limit", 2),
        load_best_model_at_end=t_cfg.get("load_best_model_at_end", True),
        metric_for_best_model=t_cfg.get("metric_for_best_model", "eval_loss"),
        report_to=t_cfg.get("report_to", "none"),
        seed=t_cfg.get("seed", 42),
    )


    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        pad_to_multiple_of=8,
        return_tensors="pt",
        padding=True,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # Training
    print(f"\n{'='*60}")
    print(f"  Starting training")
    print(f"  Model:        {cfg['model']['name']}")
    print(f"  Epochs:       {t_cfg['num_train_epochs']}")
    print(f"  Batch size:   {t_cfg['per_device_train_batch_size']} × {t_cfg['gradient_accumulation_steps']} grad_acc = {t_cfg['per_device_train_batch_size'] * t_cfg['gradient_accumulation_steps']} effective")
    print(f"  LoRA rank:    {cfg['lora']['r']}")
    print(f"  Max seq len:  {max_len}")
    print(f"  Output dir:   {t_cfg['output_dir']}")
    print(f"{'='*60}\n")

    train_result = trainer.train()

    # Save
    output_dir = t_cfg["output_dir"]
    adapter_dir = os.path.join(output_dir, "final_adapter")

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Adapter saved to: {adapter_dir}")
    print(f"  Train loss:   {metrics.get('train_loss', 'N/A'):.4f}")
    print(f"{'='*60}")

    # Evaluate on val
    print("\n[eval] Running final evaluation...")
    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)
    print(f"[eval] Val loss: {eval_metrics.get('eval_loss', 'N/A'):.4f}")

    return model, tokenizer, adapter_dir


# CLI

def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA finetuning for RTX 4060")
    parser.add_argument("--config",  type=str, default="configs/config.yaml")
    parser.add_argument("--model",   type=str, default=None, help="HF model name override")
    parser.add_argument("--epochs",  type=int, default=None)
    parser.add_argument("--rank",    type=int, default=None, help="LoRA rank override")
    parser.add_argument("--lr",      type=float, default=None)
    parser.add_argument("--batch",   type=int, default=None)
    parser.add_argument("--output",  type=str, default=None)
    parser.add_argument("--no-4bit", action="store_true", help="Disable QLoRA quantization")
    return parser.parse_args()


if __name__ == "__main__":
    import traceback

    args = parse_args()

    print(f"\n{'='*60}")
    print(f"  QLoRA Finetuning — RTX 4060 8 GB optimised")
    print(f"{'='*60}")

    # Check GPU
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n[gpu] {gpu_name}  |  {vram:.1f} GB VRAM")
    else:
        print("\n[WARNING] No CUDA GPU detected. Training on CPU will be extremely slow.")
        print("         Consider using Google Colab (free T4 GPU) for this workload.\n")

    try:
        print(f"\n[step 1/3] Loading configuration from: {args.config}...", flush=True)
        cfg = load_config(args.config)
        cfg = apply_cli_overrides(cfg, args)
        
        print(f"[step 2/3] Initialising training pipeline...", flush=True)
        model, tokenizer, adapter_dir = run_training(cfg)
        
        print(f"\n[done] Adapter is at: {adapter_dir}", flush=True)
        print(f"[next] Run: python src/inference.py --adapter {adapter_dir}", flush=True)
    except Exception as e:
        print(f"\n{'='*60}", flush=True)
        print(f"  ERROR: {e}", flush=True)
        print(f"{'='*60}", flush=True)
        traceback.print_exc()
        sys.exit(1)