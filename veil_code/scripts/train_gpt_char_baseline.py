"""GPT char-level baseline para Pareto comparison vs Diffusion VEIL.

~1.7x menos params que VEIL (la cantidad de speedup esperado de diffusion N=10 K=4).
Compute matched aproximadamente: si VEIL inference es 1.7x más rápido,
GPT necesita 1.7x menos params para misma wall-clock.

Smaller GPT: 4 layers, hidden 192 (vs VEIL 6 layers, hidden 256).
Train 25000 steps mismo budget que diffusion VEIL.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.data.char_render import (
    FineWebCharBlockDataset, collate_char_blocks, CHAR_VOCAB,
)
from veil.models.transformer import StandardCausalTransformer


# === Smaller config ~half params ===
CONTEXT_LEN = 256
HIDDEN = 192
LAYERS = 4
HEADS = 6
FFN = 768
BATCH = 128  # más grande porque modelo más chico
STEPS = 25000
WARMUP = 500
LR = 6e-4
WEIGHT_DECAY = 0.1
LOG_EVERY = 100
CKPT_EVERY = 5000
RUN_NAME = 'gpt_char_baseline_smaller'


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_dir = Path('/root/veil_code/checkpoints')

    model = StandardCausalTransformer(
        vocab_size=CHAR_VOCAB,
        context_len=CONTEXT_LEN + 10,  # extra slot for sequence shifting
        n_layers=LAYERS, hidden_size=HIDDEN, n_heads=HEADS, ffn_dim=FFN,
    ).to(device)
    print(f'GPT char smaller: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params', flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)

    def lr_lambda(step):
        if step < WARMUP:
            return step / max(1, WARMUP)
        progress = (step - WARMUP) / max(1, STEPS - WARMUP)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = LambdaLR(optimizer, lr_lambda)

    # Use the char dataset but treat as next-char CE (need to combine context+target into one sequence)
    ds = FineWebCharBlockDataset(n=10, context_len=CONTEXT_LEN, seed=42)
    loader = DataLoader(ds, batch_size=BATCH, collate_fn=collate_char_blocks, num_workers=0)
    iterator = iter(loader)

    model.train()
    t0 = time.time()
    for step in range(1, STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader); batch = next(iterator)

        # Concatenate context + target into single sequence for next-char prediction
        ids = torch.cat([batch['context_ids'], batch['target_ids']], dim=1).to(device)
        # ids: (B, context_len + n)
        logits = model(ids[:, :-1])
        targets = ids[:, 1:]
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % LOG_EVERY == 0:
            elapsed = time.time() - t0
            sps = LOG_EVERY / elapsed
            t0 = time.time()
            print(f'step {step}/{STEPS} | ce {loss.item():.4f} | sps {sps:.2f}', flush=True)

        if step % CKPT_EVERY == 0 or step == STEPS:
            ckpt_path = ckpt_dir / f'{RUN_NAME}_step{step:08d}.pt'
            torch.save({'model': model.state_dict(), 'step': step}, ckpt_path)
            print(f'saved {ckpt_path.name}', flush=True)

    print('Training complete.')


if __name__ == '__main__':
    main()
