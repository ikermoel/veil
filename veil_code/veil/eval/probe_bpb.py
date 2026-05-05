"""Probe-based BPB para VEIL pixel-only.

Procedimiento:
1. Cargar checkpoint VEIL entrenado
2. Congelar transformer + pixel_head + CNN
3. Atachar un VocabHead UNTIED nuevo (Linear hidden->vocab, ~12.87M params)
4. Entrenar SOLO el probe con CE durante N_PROBE_STEPS sobre los hidden states
   de los BLANK del transformer congelado
5. Computar BPB usando el probe entrenado

Mide: "qué tan bien los hidden states de los BLANK codifican información
lingüística que un clasificador lineal puede extraer". Equivalente a linear
probing en self-supervised learning.
"""
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from ..data.dataset import FineWebBlockDataset, collate_blocks
from ..data.tokenizer import get_tokenizer
from ..models.baselines import build_model
from ..training.checkpoint import load_checkpoint, find_latest_checkpoint
from ..utils.env import get_paths, get_device


N_PROBE_STEPS = 500
PROBE_LR = 3e-3


@torch.no_grad()
def _get_blank_hiddens(model, context_ids):
    return model.transformer(context_ids)


def train_probe(model: nn.Module, cfg: DictConfig, device, n_steps: int = N_PROBE_STEPS):
    """Entrena un probe lineal sobre los hidden states del transformer congelado."""
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    probe = nn.Linear(cfg.model.hidden_size, cfg.model.vocab_size, bias=False).to(device)
    nn.init.normal_(probe.weight, std=0.02)

    optimizer = torch.optim.AdamW(probe.parameters(), lr=PROBE_LR, weight_decay=0.01)

    ds = FineWebBlockDataset(
        n=cfg.model.n_blanks,
        context_len=cfg.model.context_len,
        split='train',
        subset=cfg.data.subset,
        seed=cfg.data.seed + 7777,
    )
    loader = DataLoader(ds, batch_size=cfg.training.batch_size, collate_fn=collate_blocks, num_workers=0)

    iterator = iter(loader)
    for step in range(n_steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        ctx = batch['context_ids'].to(device)
        targets = batch['target_ids'].to(device)

        with torch.no_grad():
            blank_hiddens = model.transformer(ctx)

        logits = probe(blank_hiddens)
        B, N, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * N, V), targets.reshape(B * N))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0 or step == n_steps - 1:
            print(f'  probe step {step}/{n_steps} | loss {loss.item():.4f}')

    probe.eval()
    return probe


def compute_probe_bpb(cfg: DictConfig, ckpt_path: Path | None = None, max_batches: int = 100) -> dict:
    paths = get_paths()
    device = get_device()
    model = build_model(cfg).to(device)

    if ckpt_path is None:
        ckpt_path = find_latest_checkpoint(paths['checkpoints'], cfg.config_name)
    assert ckpt_path is not None, f'No checkpoint para {cfg.config_name}'
    load_checkpoint(ckpt_path, model, map_location=device)

    print(f'\n=== Probe-BPB: {cfg.config_name} ===')
    print(f'Loaded {ckpt_path.name}')

    probe = train_probe(model, cfg, device)
    model.eval()

    ds = FineWebBlockDataset(
        n=cfg.model.n_blanks,
        context_len=cfg.model.context_len,
        split='train',
        subset=cfg.data.subset,
        seed=cfg.data.seed + 9999,
    )
    loader = DataLoader(ds, batch_size=cfg.training.batch_size, collate_fn=collate_blocks, num_workers=0)
    tok = get_tokenizer()

    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            ctx = batch['context_ids'].to(device)
            targets = batch['target_ids'].to(device)
            blank_hiddens = model.transformer(ctx)
            logits = probe(blank_hiddens)
            B, N, V = logits.shape

            nll = F.cross_entropy(
                logits.reshape(B * N, V), targets.reshape(B * N), reduction='sum'
            )
            total_nll += nll.item()
            total_tokens += B * N
            total_bytes += sum(len(tok.decode(targets[b].tolist()).encode('utf-8')) for b in range(B))

    bits_per_token = (total_nll / math.log(2)) / total_tokens
    bpb = (total_nll / math.log(2)) / total_bytes if total_bytes > 0 else float('nan')

    return {
        'config': cfg.config_name,
        'method': 'probe',
        'tokens': total_tokens,
        'bytes': total_bytes,
        'bits_per_token': bits_per_token,
        'bpb': bpb,
    }
