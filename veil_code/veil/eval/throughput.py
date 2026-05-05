"""Throughput wall-clock en tokens/segundo. Métrica primaria de velocidad.

Para que la comparación sea justa, todas las medidas deben hacerse en el
mismo hardware. El tiempo incluye: transformer + (CNN si aplica) + (OCR si aplica).
"""
import time
from pathlib import Path

import torch
from omegaconf import DictConfig

from ..data.tokenizer import EOS_TOKEN_ID
from ..models.baselines import build_model
from ..training.checkpoint import load_checkpoint, find_latest_checkpoint
from ..utils.env import get_paths, get_device


@torch.no_grad()
def measure_throughput(
    cfg: DictConfig,
    n_tokens_to_generate: int = 1024,
    n_warmup_runs: int = 2,
    n_timed_runs: int = 5,
    use_ocr: bool = True,
    ckpt_path: Path | None = None,
) -> dict:
    paths = get_paths()
    device = get_device()
    model = build_model(cfg).to(device)

    if ckpt_path is None:
        ckpt_path = find_latest_checkpoint(paths['checkpoints'], cfg.config_name)
    if ckpt_path is not None:
        load_checkpoint(ckpt_path, model, map_location=device)
    model.eval()

    mtype = cfg.model.type
    prompt = [EOS_TOKEN_ID] * 16

    if mtype == 'gpt':
        from ..inference.generate import generate_gpt
        gen = lambda: generate_gpt(model, prompt, n_tokens_to_generate)
    elif mtype == 'parallel':
        from ..inference.generate import generate_parallel
        n_blocks = (n_tokens_to_generate + cfg.model.n_blanks - 1) // cfg.model.n_blanks
        gen = lambda: generate_parallel(model, prompt, n_blocks)
    elif mtype == 'veil':
        from ..inference.generate import generate_veil
        n_blocks = (n_tokens_to_generate + cfg.model.n_blanks - 1) // cfg.model.n_blanks
        gen = lambda: generate_veil(model, prompt, n_blocks, use_ocr=use_ocr)
    else:
        raise ValueError(mtype)

    for _ in range(n_warmup_runs):
        gen()

    if device.type == 'cuda':
        torch.cuda.synchronize()

    times = []
    for _ in range(n_timed_runs):
        t0 = time.perf_counter()
        gen()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    avg_time = sum(times) / len(times)
    tokens_per_sec = n_tokens_to_generate / avg_time
    return {
        'config': cfg.config_name,
        'n_tokens': n_tokens_to_generate,
        'avg_time_sec': avg_time,
        'tokens_per_sec': tokens_per_sec,
        'all_times': times,
    }
