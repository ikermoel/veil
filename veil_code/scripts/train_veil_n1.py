"""Entrena las 2 configs experimentales VEIL N=1 (imagen-como-medio aislada).

Se corre DESPUÉS de train_veil_pixel_only para comparar:
  - VEIL N=1 sin CNN vs VEIL N=1 con CNN: ¿el CNN aporta a 1 token por paso?
  - VEIL N=1 vs gpt_10m (mismo budget de cómputo): ¿la imagen aporta sobre next-token clásico?
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.utils.config import load_config
from veil.training.loop import train


N1_CONFIGS = [
    'configs/veil_10m_n1_nocnn.yaml',
    'configs/veil_10m_n1.yaml',
]


def main():
    for cfg_path in N1_CONFIGS:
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
