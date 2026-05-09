#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  setup.sh — One-click environment setup (Linux / Mac)
#  Run once:  chmod +x setup.sh && ./setup.sh
# ─────────────────────────────────────────────────────────────

set -e

echo ""
echo " QLoRA Finetuning Setup — RTX 4060 8GB"
echo " ========================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo " ERROR: python3 not found. Install Python 3.10+ first."
    exit 1
fi

PYTHON=$(command -v python3)
echo " Using Python: $($PYTHON --version)"

echo ""
echo " [1/4] Upgrading pip..."
$PYTHON -m pip install --upgrade pip --quiet

echo ""
echo " [2/4] Installing PyTorch with CUDA 12.1 support..."
echo "       (Downloads ~2GB — takes a few minutes)"
$PYTHON -m pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121 --quiet

echo ""
echo " [3/4] Installing remaining requirements..."
$PYTHON -m pip install -r requirements.txt --quiet

echo ""
echo " [4/4] Verifying installation..."
$PYTHON src/utils.py --check_env
echo ""
$PYTHON src/utils.py --check_gpu

echo ""
echo " ========================================"
echo "  Setup complete!"
echo "  Next steps:"
echo "    python src/utils.py --dataset_stats"
echo "    python src/train.py"
echo "    python src/inference.py"
echo " ========================================"
echo ""
