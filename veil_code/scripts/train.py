"""CLI entrypoint para training. Uso:

    python -m scripts.train --config configs/veil_1m_n20.yaml

Diseñado para correrse en RunPod via SSH/terminal o en Colab via shell.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.utils.config import load_config
from veil.training.loop import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path al YAML de config')
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg)


if __name__ == '__main__':
    main()
