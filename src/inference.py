"""
Inference script for LoRA adapter.
"""
# Fix Windows CUDA initialization
from datasets import Dataset
Dataset.from_list([])

import os
import sys
import json
import argparse
import warnings
from typing import Optional
from functools import partial

# Windows terminal UTF-8
if sys.platform == "win32" and getattr(sys.stdout, 'encoding', None) != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

print = partial(print, flush=True)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# Import prompt builder
sys.path.insert(0, os.path.dirname(__file__))
from train import build_prompt, PROMPT_TEMPLATES

def load_model(
    adapter_path: str,
    base_model_name: Optional[str] = None,
    use_4bit: bool = True,
    merge_weights: bool = False,
    template: str = "mistral_instruct",
):
    """
    Load the finetuned model from the adapter path.

    The adapter directory contains:
      - adapter_config.json  (LoRA settings + base model name)
      - adapter_model.bin    (LoRA weights)
      - tokenizer files
    """
    import json

    # Read base model name from adapter config if not provided
    if base_model_name is None:
        cfg_path = os.path.join(adapter_path, "adapter_config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                adapter_cfg = json.load(f)
            base_model_name = adapter_cfg.get("base_model_name_or_path", "")
        if not base_model_name:
            raise ValueError(
                "Could not determine base model from adapter config. "
                "Pass --base_model explicitly."
            )

    print(f"\n[load] Base model:  {base_model_name}")
    print(f"[load] Adapter:     {adapter_path}")
    print(f"[load] 4-bit:       {use_4bit}")
    print(f"[load] Merge:       {merge_weights}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Quantization config
    if use_4bit and not merge_weights:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb_config = None

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16 if not use_4bit else None,
    )

    # Apply LoRA adapter
    model = PeftModel.from_pretrained(base_model, adapter_path)

    if merge_weights:
        print("[load] Merging LoRA weights into base model (this takes a moment)...")
        model = model.merge_and_unload()
        model = model.half()
        print("[load] Merge complete — adapter absorbed into weights")

    model.eval()

    if torch.cuda.is_available():
        vram = torch.cuda.memory_allocated() / 1e9
        print(f"[load] VRAM in use: {vram:.2f} GB")

    return model, tokenizer


def generate(
    model,
    tokenizer,
    instruction: str,
    context: str = "",
    template: str = "mistral_instruct",
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.15,
    do_sample: bool = True,
) -> str:
    prompt = build_prompt(
        instruction=instruction,
        context=context,
        template_name=template,
        inference=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            top_k=top_k if do_sample else 50,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the new tokens
    new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def interactive_chat(model, tokenizer, template: str, gen_kwargs: dict):
    print(f"\n{'='*60}")
    print("  Finetuned IT Helpdesk Assistant")
    print("  Type 'exit' to quit | 'clear' to restart conversation")
    print(f"{'='*60}\n")

    while True:
        try:
            instruction = input("You: ").strip()
            if not instruction:
                continue
            if instruction.lower() in ("exit", "quit"):
                print("Goodbye!")
                break
            if instruction.lower() == "clear":
                print("Conversation cleared.\n")
                continue

            context = input("Additional context (Enter to skip): ").strip()

            print("\nAssistant: ", end="", flush=True)
            response = generate(model, tokenizer, instruction, context, template, **gen_kwargs)
            print(response)
            print()

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"[error] {e}")


def run_benchmark(model, tokenizer, template: str, gen_kwargs: dict):
    """Run the model on a fixed set of IT helpdesk questions."""
    test_cases = [
        {
            "instruction": "My WiFi keeps disconnecting every few minutes but other devices are fine.",
            "context": "Windows 11 laptop, router 10 metres away.",
        },
        {
            "instruction": "My PC is overheating during games and shutting down. GPU reaches 95 degrees.",
            "context": "Custom desktop, RTX 3070, 18 months old.",
        },
        {
            "instruction": "I got a Blue Screen with MEMORY_MANAGEMENT error three times this week.",
            "context": "Windows 10, 16GB RAM, two sticks.",
        },
        {
            "instruction": "How do I set up Windows to automatically back up my files every day?",
            "context": "Windows 11, I have a 2TB external hard drive available.",
        },
        {
            "instruction": "My laptop takes 8 minutes to start up. It has an SSD and 16GB RAM.",
            "context": "",
        },
    ]

    print(f"\n{'='*60}")
    print("  Benchmark Evaluation")
    print(f"{'='*60}")

    for i, tc in enumerate(test_cases, 1):
        print(f"\n[Q{i}] {tc['instruction']}")
        if tc["context"]:
            print(f"  Context: {tc['context']}")
        print("-" * 50)
        response = generate(
            model, tokenizer,
            tc["instruction"], tc["context"],
            template, **gen_kwargs
        )
        print(response)
        print()


def batch_inference(model, tokenizer, input_file: str, output_file: str, template: str, gen_kwargs: dict):
    """Process questions from a text file, one per line."""
    with open(input_file, "r", encoding="utf-8") as f:
        questions = [line.strip() for line in f if line.strip()]

    print(f"[batch] Processing {len(questions)} questions from {input_file}")
    results = []

    for i, q in enumerate(questions, 1):
        print(f"  [{i}/{len(questions)}] {q[:70]}...")
        response = generate(model, tokenizer, q, "", template, **gen_kwargs)
        results.append({"question": q, "answer": response})

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"[batch] Results saved to {output_file}")


def save_merged_model(model, tokenizer, save_path: str):
    """Save the merged model (LoRA absorbed) for deployment without PEFT dependency."""
    print(f"\n[save] Saving merged model to: {save_path}")
    os.makedirs(save_path, exist_ok=True)
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"[save] Done. Load with AutoModelForCausalLM.from_pretrained('{save_path}')")


def parse_args():
    parser = argparse.ArgumentParser(description="Inference with finetuned LoRA model")
    parser.add_argument("--adapter",      type=str, default="./outputs/final_adapter", help="Path to LoRA adapter directory")
    parser.add_argument("--base_model",   type=str, default=None, help="Base model name (inferred from adapter if not set)")
    parser.add_argument("--template",     type=str, default="mistral_instruct", choices=list(PROMPT_TEMPLATES.keys()))
    parser.add_argument("--question",     type=str, default=None, help="Single question to answer")
    parser.add_argument("--context",      type=str, default="",   help="Extra context for the question")
    parser.add_argument("--batch",        type=str, default=None, help="Path to .txt file with questions (one per line)")
    parser.add_argument("--batch_out",    type=str, default="batch_results.json")
    parser.add_argument("--benchmark",    action="store_true", help="Run built-in benchmark questions")
    parser.add_argument("--merge",        action="store_true", help="Merge LoRA weights into base model before inference")
    parser.add_argument("--save_merged",  type=str, default=None, help="Path to save the merged model")
    parser.add_argument("--no_4bit",      action="store_true", help="Disable 4-bit quantization")
    parser.add_argument("--max_tokens",   type=int,   default=512)
    parser.add_argument("--temperature",  type=float, default=0.7)
    parser.add_argument("--top_p",        type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("\n" + "="*60)
    print("  QLoRA Inference — RTX 4060 8 GB optimised")
    print("="*60)

    print(f"\n[step 1/2] Loading model and adapter: {args.adapter}...", flush=True)
    model, tokenizer = load_model(

        adapter_path=args.adapter,
        base_model_name=args.base_model,
        use_4bit=not args.no_4bit,
        merge_weights=args.merge,
        template=args.template,
    )

    if args.save_merged and args.merge:
        save_merged_model(model, tokenizer, args.save_merged)

    gen_kwargs = {
        "max_new_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
    }

    if args.question:
        print(f"\n[Q] {args.question}")
        if args.context:
            print(f"[Context] {args.context}")
        print("-" * 50)
        print(generate(model, tokenizer, args.question, args.context, args.template, **gen_kwargs))

    elif args.batch:
        batch_inference(model, tokenizer, args.batch, args.batch_out, args.template, gen_kwargs)

    elif args.benchmark:
        run_benchmark(model, tokenizer, args.template, gen_kwargs)

    else:
        interactive_chat(model, tokenizer, args.template, gen_kwargs)
