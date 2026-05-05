#!/usr/bin/env bash
# Setup automatizado para AMD MI300X DO droplet con ROCm 7.0.
# Corre desde dentro de /root/veil_code:
#   chmod +x setup_amd.sh && ./setup_amd.sh
set -e

echo "=== VEIL Setup en MI300X / ROCm ==="

echo ""
echo "[1/5] Verificando GPU..."
rocm-smi --showid --showproductname || { echo "ERROR: rocm-smi no disponible"; exit 1; }

echo ""
echo "[2/5] Verificando PyTorch ROCm..."
python -c "import torch; print(f'torch={torch.__version__}, hip={torch.version.hip}, cuda_avail={torch.cuda.is_available()}, device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')"

echo ""
echo "[3/5] Instalando dependencias Python (sin Paddle)..."
pip install --upgrade pip --quiet
pip install --quiet \
    transformers>=4.40.0 \
    datasets>=2.18.0 \
    Pillow>=10.0.0 \
    omegaconf>=2.3.0 \
    wandb>=0.16.0 \
    tqdm>=4.66.0 \
    numpy>=1.24.0 \
    einops>=0.7.0
echo "Dependencias instaladas."

echo ""
echo "[4/5] Instalando font DejaVu..."
apt-get update -qq
apt-get install -y -qq fonts-dejavu fonts-dejavu-core fonts-dejavu-extra
echo "Font instalada."

echo ""
echo "[5/5] Verificando que el paquete veil/ se importa..."
cd /root/veil_code
python -c "from veil.models.baselines import build_model; from veil.utils.config import load_config; cfg = load_config('configs/gpt_10m.yaml'); m = build_model(cfg); print(f'OK build_model: {sum(p.numel() for p in m.parameters())/1e6:.2f}M params')"

echo ""
echo "=== Setup completo ==="
echo ""
echo "Próximos pasos:"
echo "  1. wandb login                    # autenticarte (token desde wandb.ai/authorize)"
echo "  2. ./run_phase2.sh                # smoke test + entrena las 8 configs"
