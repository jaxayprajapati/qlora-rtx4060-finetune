# QLoRA Finetuning on RTX 4060

Finetune Mistral-7B (or other causal LLMs) on 8GB VRAM. This repo includes fixes for Windows-specific CUDA initialization crashes and terminal encoding issues.

## Setup

1. Create a virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install PyTorch (CUDA 12.1):
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

3. Install requirements:
```powershell
pip install -r requirements.txt
```

## Training

1. Put your training data in `data/train.json`.
2. Update settings in `configs/config.yaml`.
3. Start training:
```powershell
python src/train.py
```

## Inference

Run a single question:
```powershell
python src/inference.py --question "How do I fix a blue screen?"
```

Compare base model vs. adapter (no reload):
```powershell
python src/compare_models.py --question "My PC is slow"
```

## Notes
- **Windows Fix**: The scripts include a `datasets` warmup at the top to prevent Exit Code 5 crashes.
- **VRAM**: Peak usage is ~5.5GB for Mistral-7B.

## License
MIT
