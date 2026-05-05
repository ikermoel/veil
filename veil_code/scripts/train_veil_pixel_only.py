"""Solo entrena los 4 VEIL configs en modo pixel-only (use_vocab_head: false).

Asume que GPT y parallel baselines ya fueron entrenados en train_all_phase2.
Esto no los re-entrena.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.utils.config import load_config
from veil.training.loop import train


VEIL_PIXEL_CONFIGS = [
    'configs/veil_10m_n5_nocnn.yaml',
    'configs/veil_10m_n5.yaml',
    'configs/veil_10m_n20_nocnn.yaml',
    'configs/veil_10m_n20.yaml',
]


def main():
    for cfg_path in VEIL_PIXEL_CONFIGS:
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
