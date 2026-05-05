"""Training loop. Soporta los 3 tipos de modelo (gpt, parallel, veil).

Diseñado para Colab (autoresume tras timeout) y RunPod (corrida larga).
"""
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
from omegaconf import DictConfig

from ..data.dataset import FineWebBlockDataset, collate_blocks
from ..data.tokenizer import VOCAB_SIZE
from ..models.baselines import build_model
from ..utils.env import get_paths, get_device, get_dtype
from .losses import veil_loss, parallel_loss, gpt_loss, imagegpt_loss
from .checkpoint import save_checkpoint, load_checkpoint, find_latest_checkpoint


def make_lr_scheduler(optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine
    return LambdaLR(optimizer, lr_lambda)


class GPTBlockDataset(torch.utils.data.IterableDataset):
    """Para baseline GPT, ignoramos n_blanks/imagen y producimos chunks de tokens."""

    def __init__(self, context_len: int, split: str = 'train', subset: str = 'sample-10BT', seed: int = 42):
        from ..data.tokenizer import get_tokenizer, EOS_TOKEN_ID
        from datasets import load_dataset
        self.context_len = context_len
        self.split = split
        self.subset = subset
        self.seed = seed

    def __iter__(self):
        from ..data.tokenizer import get_tokenizer, EOS_TOKEN_ID
        from datasets import load_dataset
        tok = get_tokenizer()
        ds = load_dataset('HuggingFaceFW/fineweb', name=self.subset, split=self.split, streaming=True)
        ds = ds.shuffle(seed=self.seed, buffer_size=1000)
        buf = []
        for example in ds:
            ids = tok.encode(example['text'])
            buf.extend(ids)
            buf.append(EOS_TOKEN_ID)
            while len(buf) >= self.context_len:
                chunk = buf[: self.context_len]
                yield {'ids': torch.tensor(chunk, dtype=torch.long)}
                buf = buf[self.context_len :]


def collate_gpt(batch):
    return {'ids': torch.stack([b['ids'] for b in batch], dim=0)}


def build_dataloader(cfg: DictConfig, split: str = 'train') -> DataLoader:
    if cfg.model.type == 'gpt':
        ds = GPTBlockDataset(
            context_len=cfg.model.context_len,
            split=split,
            subset=cfg.data.subset,
            seed=cfg.data.seed,
        )
        return DataLoader(ds, batch_size=cfg.training.batch_size, collate_fn=collate_gpt, num_workers=0)
    ds = FineWebBlockDataset(
        n=cfg.model.n_blanks,
        context_len=cfg.model.context_len,
        split=split,
        subset=cfg.data.subset,
        seed=cfg.data.seed,
        invert_render=cfg.data.get('invert_render', False),
    )
    return DataLoader(ds, batch_size=cfg.training.batch_size, collate_fn=collate_blocks, num_workers=0)


def compute_loss(model, batch, cfg, device):
    mtype = cfg.model.type
    if mtype == 'gpt':
        ids = batch['ids'].to(device)
        out = model(ids)
        return gpt_loss(out, ids)
    if mtype == 'parallel':
        ctx = batch['context_ids'].to(device)
        targets = batch['target_ids'].to(device)
        out = model(ctx)
        return parallel_loss(out, targets)
    if mtype == 'veil':
        ctx = batch['context_ids'].to(device)
        targets = batch['target_ids'].to(device)
        target_img = batch['target_image'].to(device)
        out = model(ctx)
        return veil_loss(
            out, target_img, targets,
            alpha=cfg.training.get('alpha', 1.0),
            beta=cfg.training.get('beta', 1.0),
            text_weight=cfg.training.get('text_weight', 1.0),
        )
    if mtype == 'veil_imagegpt':
        ctx = batch['context_ids'].to(device)
        target_img = batch['target_image'].to(device)
        out = model(ctx)
        return imagegpt_loss(out, target_img)
    raise ValueError(mtype)


def train(cfg: DictConfig) -> None:
    paths = get_paths()
    device = get_device()
    dtype = get_dtype() if cfg.training.get('mixed_precision', True) else torch.float32

    run_name = cfg.config_name
    print(f'=== Training {run_name} ===')
    print(f'Device: {device} | dtype: {dtype}')

    model = build_model(cfg).to(device)
    n_params = model.num_params() if hasattr(model, 'num_params') else {'total': sum(p.numel() for p in model.parameters())}
    print('Params:', {k: f'{v/1e6:.2f}M' for k, v in n_params.items()})

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        betas=(0.9, 0.95),
        weight_decay=cfg.training.weight_decay,
    )
    total_steps = cfg.training.total_steps
    scheduler = make_lr_scheduler(optimizer, cfg.training.warmup_steps, total_steps)

    start_step = 0
    ckpt_path_latest = find_latest_checkpoint(paths['checkpoints'], run_name)
    if ckpt_path_latest is not None:
        meta = load_checkpoint(ckpt_path_latest, model, optimizer, scheduler, map_location=device)
        start_step = meta['step']
        print(f'Resumed from {ckpt_path_latest.name} at step {start_step}')

    use_wandb = cfg.training.get('wandb', True)
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project=cfg.training.get('wandb_project', 'veil'),
                name=run_name,
                config=dict(cfg),
                resume='allow',
            )
        except Exception as e:
            print(f'wandb init failed: {e}; continuing without wandb')
            use_wandb = False

    loader = build_dataloader(cfg, split='train')
    iterator = iter(loader)

    log_every = cfg.training.get('log_every', 20)
    ckpt_every = cfg.training.get('ckpt_every', 500)
    grad_accum = cfg.training.get('grad_accum', 1)

    model.train()
    step = start_step
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    while step < total_steps:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        with torch.amp.autocast('cuda', dtype=dtype, enabled=(device.type == 'cuda' and dtype != torch.float32)):
            loss_out = compute_loss(model, batch, cfg, device)
            loss = loss_out.total / grad_accum

        loss.backward()

        if (step + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        step += 1

        if step % log_every == 0:
            elapsed = time.time() - t0
            steps_per_sec = log_every / elapsed
            t0 = time.time()
            log = {
                'step': step,
                'loss/total': loss_out.total.item(),
                'lr': scheduler.get_last_lr()[0],
                'steps_per_sec': steps_per_sec,
            }
            if loss_out.pixel_draft is not None:
                log['loss/pixel_draft'] = loss_out.pixel_draft.item()
            if loss_out.pixel_refined is not None:
                log['loss/pixel_refined'] = loss_out.pixel_refined.item()
            if loss_out.vocab_ce is not None:
                log['loss/vocab_ce'] = loss_out.vocab_ce.item()
                log['bpb_proxy'] = loss_out.vocab_ce.item() / math.log(2)
            print(f'step {step}/{total_steps} | loss {log["loss/total"]:.4f} | sps {steps_per_sec:.2f}')
            if use_wandb:
                wandb.log(log, step=step)

        if step % ckpt_every == 0 or step == total_steps:
            ckpt_path = paths['checkpoints'] / f'{run_name}_step{step:08d}.pt'
            save_checkpoint(ckpt_path, model, optimizer, scheduler, step)
            print(f'saved {ckpt_path.name}')

    print('Training complete.')
    if use_wandb:
        wandb.finish()
