"""
Compare base model vs finetuned LoRA adapter.
"""
# Fix Windows CUDA initialization
from datasets import Dataset
Dataset.from_list([])

import os
import sys
import argparse
import torch
from functools import partial
from typing import Optional

# Windows terminal UTF-8
if sys.platform == "win32" and sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')



print = partial(print, flush=True)

# Add src to path for imports
sys.path.insert(0, os.path.dirname(__file__))
from inference import load_model, generate

def main():
    parser = argparse.ArgumentParser(description="Compare base vs finetuned model")
    parser.add_argument("--adapter",   type=str,   default="./outputs/final_adapter")
    parser.add_argument("--question",  type=str,   required=True)
    parser.add_argument("--context",   type=str,   default="")
    parser.add_argument("--template",  type=str,   default="mistral_instruct")
    parser.add_argument("--max_tokens",type=int,   default=300)
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  Model Comparison: Base vs Finetuned")
    print("="*60)

    # 1. Load Model (with Adapter)
    print(f"\n[1/3] Loading model and adapter: {args.adapter}...")
    model, tokenizer = load_model(
        adapter_path=args.adapter,
        use_4bit=True
    )

    gen_kwargs = {
        "max_new_tokens": args.max_tokens,
        "temperature": 0.1,  # Lower temperature for more deterministic comparison
        "do_sample": True
    }

    # 2. Generate with Finetuned Model
    print(f"\n[2/3] Generating response with FINETUNED model...")
    finetuned_response = generate(
        model, tokenizer, args.question, args.context, args.template, **gen_kwargs
    )

    # 3. Generate with Base Model (Adapter Disabled)
    print(f"\n[3/3] Generating response with BASE model (adapter disabled)...")
    with model.disable_adapter():
        base_response = generate(
            model, tokenizer, args.question, args.context, args.template, **gen_kwargs
        )

    # 4. Display Results
    print("\n" + "="*60)
    print(f" QUESTION: {args.question}")
    if args.context:
        print(f" CONTEXT:  {args.context}")
    print("="*60)

    print("\n--- BASE MODEL RESPONSE ---")
    print(base_response.strip())
    
    print("\n" + "-"*60)
    
    print("\n--- FINETUNED MODEL RESPONSE ---")
    print(finetuned_response.strip())
    print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    main()
