"""Lanza las 8 configs de Phase 2 (10M) en serie. Diseñado para correrse en
hardware tipo MI300/A100 via SSH, con autoresume tras corte.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.utils.config import load_config
from veil.training.loop import train


PHASE2_CONFIGS = [
    'configs/gpt_10m.yaml',
    'configs/parallel_10m_n4.yaml',
    'configs/parallel_10m_n5.yaml',
    'configs/parallel_10m_n20.yaml',
    'configs/veil_10m_n5_nocnn.yaml',
    'configs/veil_10m_n5.yaml',
    'configs/veil_10m_n20_nocnn.yaml',
    'configs/veil_10m_n20.yaml',
]


def main():
    for cfg_path in PHASE2_CONFIGS:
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
