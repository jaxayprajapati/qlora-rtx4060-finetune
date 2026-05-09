@echo off
REM ─────────────────────────────────────────────────────────────
REM  setup.bat — One-click environment setup for RTX 4060
REM  Run this ONCE before training. Then use train.bat to train.
REM ─────────────────────────────────────────────────────────────

echo.
echo  QLoRA Finetuning Setup — RTX 4060 8GB
echo  ========================================
echo.

REM Check Python
python --version > nul 2>&1
if %errorlevel% neq 0 (
    echo  ERROR: Python not found. Install from https://python.org
    pause
    exit /b 1
)

echo  [1/4] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo  [2/4] Installing PyTorch with CUDA 12.1 support...
echo  (This downloads ~2GB — takes a few minutes)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo.
echo  [3/4] Installing remaining requirements...
pip install -r requirements.txt

echo.
echo  [4/4] Verifying installation...
python src/utils.py --check_env
python src/utils.py --check_gpu

echo.
echo  ========================================
echo   Setup complete!
echo   Next steps:
echo     1. Run dataset check:  python src/utils.py --dataset_stats
echo     2. Start training:     python src/train.py
echo     3. Run inference:      python src/inference.py
echo  ========================================
echo.
pause
