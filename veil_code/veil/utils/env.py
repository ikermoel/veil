"""Detección de entorno y resolución de paths persistentes."""
import os
from pathlib import Path


def detect_env() -> str:
    if 'COLAB_GPU' in os.environ or 'COLAB_RELEASE_TAG' in os.environ:
        return 'colab'
    if Path('/workspace').exists():
        return 'runpod'
    if Path('/root/veil_code').exists():
        return 'do_droplet'
    return 'local'


def get_paths() -> dict[str, Path]:
    env = detect_env()
    if env == 'colab':
        root = Path('/content/drive/MyDrive/veil_code')
        return {
            'root': root,
            'checkpoints': root / 'checkpoints',
            'data_cache': Path('/content/data_cache'),
            'logs': root / 'logs',
            'samples': root / 'samples',
        }
    if env == 'runpod':
        root = Path('/workspace/veil_code')
        return {
            'root': root,
            'checkpoints': root / 'checkpoints',
            'data_cache': Path('/workspace/data_cache'),
            'logs': root / 'logs',
            'samples': root / 'samples',
        }
    if env == 'do_droplet':
        root = Path('/root/veil_code')
        return {
            'root': root,
            'checkpoints': root / 'checkpoints',
            'data_cache': Path('/root/data_cache'),
            'logs': root / 'logs',
            'samples': root / 'samples',
        }
    root = Path.cwd()
    return {
        'root': root,
        'checkpoints': root / 'checkpoints',
        'data_cache': root / 'data_cache',
        'logs': root / 'logs',
        'samples': root / 'samples',
    }


def get_device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_dtype():
    import torch
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
