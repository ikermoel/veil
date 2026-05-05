"""Entrena los baselines Pareto chiquitos para comparar contra VEIL N=5 y N=20.

- gpt_2m: ~5x menos FLOPs que gpt_10m → comparación de velocidad equivalente vs VEIL N=5
- gpt_05m: ~20x menos FLOPs que gpt_10m → comparación vs VEIL N=20
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.utils.config import load_config
from veil.training.loop import train


CONFIGS = [
    'configs/gpt_2m.yaml',
    'configs/gpt_05m.yaml',
]


def main():
    for cfg_path in CONFIGS:
        full = Path(ROOT) / cfg_path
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
