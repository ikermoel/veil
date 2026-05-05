"""Lanza las 8 configs de Phase 1 en serie (para Colab).

Útil para automatizar la sesión: una celda llama a este script y entrena
todo lo que pueda hasta el timeout de Colab. Si la sesión se cae, al
re-lanzar el script cada config resume desde su último checkpoint.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.utils.config import load_config
from veil.training.loop import train


PHASE1_CONFIGS = [
    'configs/gpt_1m.yaml',
    'configs/parallel_1m_n4.yaml',
    'configs/parallel_1m_n5.yaml',
    'configs/parallel_1m_n20.yaml',
    'configs/veil_1m_n5_nocnn.yaml',
    'configs/veil_1m_n5.yaml',
    'configs/veil_1m_n20_nocnn.yaml',
    'configs/veil_1m_n20.yaml',
]


def main():
    for cfg_path in PHASE1_CONFIGS:
        full = Path(ROOT) / cfg_path
        if not full.exists():
            print(f'SKIP {cfg_path}: no existe')
            continue
        print(f'\n========== {cfg_path} ==========')
        t0 = time.time()
        try:
            cfg = load_config(full)
            train(cfg)
            print(f'OK {cfg_path} en {time.time() - t0:.1f}s')
        except Exception as e:
            print(f'FAIL {cfg_path}: {e}')
            import traceback; traceback.print_exc()


if __name__ == '__main__':
    main()
