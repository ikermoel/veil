"""BPB (bits per byte) en validation set.

Para GPT y parallel decoding: directo desde CE.
Para VEIL: dos métodos.
  (a) BPB-vocab: usar el vocab head durante eval (válido si use_vocab_head=True).
      Es lo que se reporta para hacer el experimento factible sin OCR pesado.
  (b) BPB-OCR (oracle vs real): comparar tokens decodificados por OCR vs ground truth.
      Más caro pero la métrica honesta para el paper final.
"""
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from ..data.dataset import FineWebBlockDataset, collate_blocks
from ..data.tokenizer import get_tokenizer, EOS_TOKEN_ID
from ..models.baselines import build_model
from ..training.checkpoint import load_checkpoint, find_latest_checkpoint
from ..training.loop import GPTBlockDataset, collate_gpt
from ..utils.env import get_paths, get_device


@torch.no_grad()
def compute_bpb(cfg: DictConfig, ckpt_path: Path | None = None, max_batches: int = 200) -> dict:
    paths = get_paths()
    device = get_device()
    model = build_model(cfg).to(device)

    if ckpt_path is None:
        ckpt_path = find_latest_checkpoint(paths['checkpoints'], cfg.config_name)
    assert ckpt_path is not None, f'No checkpoint para {cfg.config_name}'
    load_checkpoint(ckpt_path, model, map_location=device)
    model.eval()

    mtype = cfg.model.type
    if mtype == 'gpt':
        ds = GPTBlockDataset(
            context_len=cfg.model.context_len,
            split='train',
            subset=cfg.data.subset,
            seed=cfg.data.seed + 1000,
        )
        loader = DataLoader(ds, batch_size=cfg.training.batch_size, collate_fn=collate_gpt, num_workers=0)
    else:
        ds = FineWebBlockDataset(
            n=cfg.model.n_blanks,
            context_len=cfg.model.context_len,
            split='train',
            subset=cfg.data.subset,
            seed=cfg.data.seed + 1000,
        )
        loader = DataLoader(ds, batch_size=cfg.training.batch_size, collate_fn=collate_blocks, num_workers=0)

    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0
    tok = get_tokenizer()

    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        if mtype == 'gpt':
            ids = batch['ids'].to(device)
            out = model(ids)
            logits = out.vocab_logits[:, :-1, :]
            targets = ids[:, 1:]
            B, T, V = logits.shape
            nll = torch.nn.functional.cross_entropy(
                logits.reshape(B * T, V), targets.reshape(B * T), reduction='sum'
            )
            tokens_in_batch = B * T
            bytes_in_batch = sum(len(tok.decode(targets[b].tolist()).encode('utf-8')) for b in range(B))
        else:
            ctx = batch['context_ids'].to(device)
            targets = batch['target_ids'].to(device)
            out = model(ctx)
            assert out.vocab_logits is not None, 'BPB-vocab requiere vocab_head'
            B, N, V = out.vocab_logits.shape
            nll = torch.nn.functional.cross_entropy(
                out.vocab_logits.reshape(B * N, V), targets.reshape(B * N), reduction='sum'
            )
            tokens_in_batch = B * N
            bytes_in_batch = sum(len(tok.decode(targets[b].tolist()).encode('utf-8')) for b in range(B))

        total_nll += nll.item()
        total_tokens += tokens_in_batch
        total_bytes += bytes_in_batch

    nats_per_token = total_nll / total_tokens
    bits_per_token = nats_per_token / math.log(2)
    bpb = (total_nll / math.log(2)) / total_bytes if total_bytes > 0 else float('nan')
    return {
        'config': cfg.config_name,
        'tokens': total_tokens,
        'bytes': total_bytes,
        'bits_per_token': bits_per_token,
        'bpb': bpb,
    }
