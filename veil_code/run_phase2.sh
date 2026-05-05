#!/usr/bin/env bash
# Smoke test + entrena las 8 configs de Phase 2 (10M).
# Corre desde /root/veil_code:
#   chmod +x run_phase2.sh && ./run_phase2.sh
set -e
cd /root/veil_code

echo "=== Smoke test (200 steps de gpt_10m) ==="
timeout 300 python -c "
from veil.utils.config import load_config
from veil.training.loop import train
cfg = load_config('configs/gpt_10m.yaml')
cfg.training.total_steps = 200
cfg.training.ckpt_every = 200
cfg.config_name = 'smoke_test'
train(cfg)
" || echo "Smoke test terminó (o se cortó por timeout)"

echo ""
echo "=== Entrenando las 8 configs de Phase 2 ==="
echo "Esto tarda ~2-3h en MI300X. Use tmux/screen si quieres detach."
python -m scripts.train_all_phase2 2>&1 | tee phase2.log

echo ""
echo "=== Generando tabla de resultados ==="
python -m scripts.eval_table \
    --configs configs/gpt_10m.yaml configs/parallel_10m_n4.yaml \
              configs/parallel_10m_n5.yaml configs/parallel_10m_n20.yaml \
              configs/veil_10m_n5_nocnn.yaml configs/veil_10m_n5.yaml \
              configs/veil_10m_n20_nocnn.yaml configs/veil_10m_n20.yaml \
    --out results/phase2.csv \
    --no_ocr

echo ""
echo "=== Listo ==="
echo "Resultados: cat results/phase2.csv"
