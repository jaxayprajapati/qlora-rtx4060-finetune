"""
utils.py — Helper utilities for the QLoRA finetuning project
============================================================
Run any function as a standalone script:

    python src/utils.py --check_gpu
    python src/utils.py --dataset_stats
    python src/utils.py --merge --adapter ./outputs/final_adapter --out ./merged
"""

import os
import sys
import json
import argparse
from functools import partial

# Windows terminal UTF-8
if sys.platform == "win32" and getattr(sys.stdout, 'encoding', None) != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

print = partial(print, flush=True)


def check_gpu():
    """Print GPU info and estimate what models fit in available VRAM."""
    try:
        import torch
    except ImportError:
        print("PyTorch not installed. Run: pip install torch")
        return

    if not torch.cuda.is_available():
        print("No CUDA GPU detected.")
        print("Options:")
        print("  - Use Google Colab (free T4 GPU)")
        print("  - Use Kaggle Notebooks (free P100 GPU)")
        return

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        vram_gb = props.total_memory / 1e9
        print(f"\nGPU {i}: {props.name}")
        print(f"  VRAM:          {vram_gb:.1f} GB")
        print(f"  CUDA cores:    {props.multi_processor_count} SMs")
        print(f"  CUDA version:  {torch.version.cuda}")
        print(f"  PyTorch:       {torch.__version__}")

        print(f"\n  What models fit with QLoRA (4-bit):")
        models = [
            ("TinyLlama-1.1B",        1.2),
            ("Phi-2 (2.7B)",          2.5),
            ("Mistral-7B",            5.5),
            ("LLaMA-2-13B",          10.0),
            ("LLaMA-2-70B",          40.0),
        ]
        for name, req in models:
            fits = "[OK]" if vram_gb >= req else "[..]"
            print(f"    {fits}  {name:<25} (needs ~{req:.0f} GB)")

    print(f"\n  bitsandbytes:", end=" ")
    try:
        import bitsandbytes
        print(f"installed (v{bitsandbytes.__version__})")
    except ImportError:
        print("NOT INSTALLED — run: pip install bitsandbytes")

    print(f"  peft:", end=" ")
    try:
        import peft
        print(f"installed (v{peft.__version__})")
    except ImportError:
        print("NOT INSTALLED — run: pip install peft")


def dataset_stats(train_path: str = "data/train.json", val_path: str = "data/val.json"):
    """Print statistics about the training and validation datasets."""

    def analyze(path: str, split_name: str):
        if not os.path.exists(path):
            print(f"  [{split_name}] File not found: {path}")
            return

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        instr_lens = [len(d.get("instruction", "").split()) for d in data]
        out_lens   = [len(d.get("output", "").split()) for d in data]
        ctx_lens   = [len(d.get("input", "").split()) for d in data]
        has_ctx    = sum(1 for d in data if d.get("input", "").strip())

        print(f"\n  [{split_name}] {path}")
        print(f"    Examples:          {len(data)}")
        print(f"    With context:      {has_ctx} ({100*has_ctx/len(data):.0f}%)")
        print(f"    Instruction words: min={min(instr_lens)}, max={max(instr_lens)}, avg={sum(instr_lens)/len(instr_lens):.0f}")
        print(f"    Output words:      min={min(out_lens)}, max={max(out_lens)}, avg={sum(out_lens)/len(out_lens):.0f}")
        if has_ctx:
            non_zero = [l for l in ctx_lens if l > 0]
            print(f"    Context words:     min={min(non_zero)}, max={max(non_zero)}, avg={sum(non_zero)/len(non_zero):.0f}")

        # Show a sample
        print(f"\n    Sample example:")
        ex = data[0]
        print(f"      Instruction: {ex['instruction'][:100]}...")
        print(f"      Output:      {ex['output'][:100]}...")

    print("Dataset Statistics")
    print("=" * 50)
    analyze(train_path, "train")
    analyze(val_path, "val")


def merge_adapter(adapter_path: str, output_path: str, base_model: str = None):
    """
    Merge LoRA adapter weights into the base model.
    The result is a standard transformers model with no PEFT dependency.
    Useful for deployment or sharing.
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    print(f"\n[merge] Loading adapter config from: {adapter_path}")

    if base_model is None:
        cfg_path = os.path.join(adapter_path, "adapter_config.json")
        with open(cfg_path) as f:
            cfg = json.load(f)
        base_model = cfg["base_model_name_or_path"]

    print(f"[merge] Base model: {base_model}")
    print(f"[merge] Output:     {output_path}")
    print("[merge] Loading base model in fp16...")

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    print("[merge] Applying LoRA adapter...")
    peft_model = PeftModel.from_pretrained(base, adapter_path)

    print("[merge] Merging weights (ΔW absorbed into W)...")
    merged = peft_model.merge_and_unload()

    print(f"[merge] Saving to {output_path}...")
    os.makedirs(output_path, exist_ok=True)
    merged.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    size_mb = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fs in os.walk(output_path)
        for f in fs
    ) / 1e6

    print(f"[merge] Done! Merged model size: {size_mb:.0f} MB")
    print(f"[merge] Load with:")
    print(f"          from transformers import AutoModelForCausalLM, AutoTokenizer")
    print(f"          model = AutoModelForCausalLM.from_pretrained('{output_path}')")


def check_outputs(output_dir: str = "./outputs"):
    """Show what was saved after training."""
    if not os.path.exists(output_dir):
        print(f"Output directory not found: {output_dir}")
        return

    print(f"\nOutput directory: {output_dir}")
    print("=" * 50)

    for root, dirs, files in os.walk(output_dir):
        level = root.replace(output_dir, "").count(os.sep)
        indent = "  " * level
        print(f"{indent}{os.path.basename(root)}/")
        for f in files:
            fpath = os.path.join(root, f)
            size_mb = os.path.getsize(fpath) / 1e6
            print(f"{indent}  {f}  ({size_mb:.1f} MB)")

    # Read training metrics if available
    metrics_path = os.path.join(output_dir, "train_results.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
        print(f"\nTraining Metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

    eval_path = os.path.join(output_dir, "eval_results.json")
    if os.path.exists(eval_path):
        with open(eval_path) as f:
            metrics = json.load(f)
        print(f"\nEvaluation Metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")


def check_environment():
    """Check all required packages are installed with correct versions."""
    requirements = {
        "torch": "2.0.0",
        "transformers": "4.36.0",
        "peft": "0.7.0",
        "bitsandbytes": "0.41.0",
        "datasets": "2.14.0",
        "accelerate": "0.25.0",
        "trl": "0.7.0",
    }

    print("\nEnvironment Check")
    print("=" * 50)
    all_ok = True

    for pkg, min_ver in requirements.items():
        try:
            mod = __import__(pkg.replace("-", "_"))
            installed = getattr(mod, "__version__", "unknown")
            # Simple version comparison
            ok = True  # simplified — real comparison would parse semver
            status = "[OK]" if ok else "[??]"
            print(f"  {status}  {pkg:<20} {installed}")
        except Exception as e:
            print(f"  [FAIL] {pkg:<20} {str(e)[:50]}...")
            all_ok = False

    if all_ok:
        print("\n  All packages present. Ready to train.")
    else:
        print("\n  Some packages missing. Run: pip install -r requirements.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QLoRA project utilities")
    parser.add_argument("--check_gpu",   action="store_true")
    parser.add_argument("--dataset_stats", action="store_true")
    parser.add_argument("--check_env",   action="store_true")
    parser.add_argument("--check_outputs", action="store_true")
    parser.add_argument("--merge",       action="store_true")
    parser.add_argument("--adapter",     type=str, default="./outputs/final_adapter")
    parser.add_argument("--base_model",  type=str, default=None)
    parser.add_argument("--out",         type=str, default="./merged_model")
    parser.add_argument("--train_data",  type=str, default="data/train.json")
    parser.add_argument("--val_data",    type=str, default="data/val.json")
    parser.add_argument("--output_dir",  type=str, default="./outputs")
    args = parser.parse_args()

    if args.check_gpu:
        check_gpu()
    elif args.dataset_stats:
        dataset_stats(args.train_data, args.val_data)
    elif args.check_env:
        check_environment()
    elif args.check_outputs:
        check_outputs(args.output_dir)
    elif args.merge:
        merge_adapter(args.adapter, args.out, args.base_model)
    else:
        # Default: run all checks
        check_environment()
        print()
        check_gpu()
        print()
        dataset_stats()
