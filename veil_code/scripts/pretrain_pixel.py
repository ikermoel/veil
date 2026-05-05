"""Pre-train del pixel head como renderer supervisado.

Modelo separado:
  target_token_id (B, N) -> embed (B, N, hidden) -> pixel_head -> image (B, 1, H, W*N)

Loss: weighted MSE (text_weight=20) contra ground truth render.

Después de 2500 steps, guardamos:
- embed.weight (vocabulario embedding pre-entrenado para rendering)
- pixel_head state_dict

Esos pesos se cargan al iniciar VEIL fine-tuning.
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
import math

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.utils.env import get_device, get_paths
from veil.data.dataset import FineWebBlockDataset, collate_blocks


N_BLANKS = 5
HIDDEN_SIZE = 256
VOCAB_SIZE = 50257
PIXEL_HEAD_CHANNELS = 64
CONTEXT_LEN = 512
BATCH_SIZE = 128
TOTAL_STEPS = 2500
WARMUP_STEPS = 150
LR = 6e-4
WEIGHT_DECAY = 0.1
TEXT_WEIGHT = 20.0
LOG_EVERY = 25
CKPT_EVERY = 500


class PixelPretrainModel(nn.Module):
    def __init__(self):
        super().__init__()
        from veil.models.pixel_head import PixelHead
        self.embed = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.pixel_head = PixelHead(HIDDEN_SIZE, N_BLANKS, PIXEL_HEAD_CHANNELS)

    def forward(self, target_ids):
        return self.pixel_head(self.embed(target_ids))


def weighted_mse(pred, target, w):
    if w == 1.0:
        return F.mse_loss(pred, target)
    weights = 1.0 + (w - 1.0) * (1.0 - target)
    return (weights * (pred - target) ** 2).mean()


def main():
    device = get_device()
    paths = get_paths()
    paths['checkpoints'].mkdir(parents=True, exist_ok=True)

    model = PixelPretrainModel().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Pretrain pixel head: {n_params/1e6:.2f}M params')

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)

    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return step / max(1, WARMUP_STEPS)
        progress = (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = LambdaLR(optimizer, lr_lambda)

    ds = FineWebBlockDataset(
        n=N_BLANKS, context_len=CONTEXT_LEN,
        split='train', subset='sample-10BT', seed=42,
        invert_render=False,
    )
    loader = DataLoader(ds, batch_size=BATCH_SIZE, collate_fn=collate_blocks, num_workers=0)

    model.train()
    iterator = iter(loader)
    t0 = time.time()
    for step in range(1, TOTAL_STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        target_ids = batch['target_ids'].to(device)
        target_img = batch['target_image'].to(device)

        pred = model(target_ids)
        loss = weighted_mse(pred, target_img, TEXT_WEIGHT)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % LOG_EVERY == 0:
            elapsed = time.time() - t0
            sps = LOG_EVERY / elapsed
            t0 = time.time()
            print(f'step {step}/{TOTAL_STEPS} | loss {loss.item():.4f} | sps {sps:.2f}', flush=True)

        if step % CKPT_EVERY == 0 or step == TOTAL_STEPS:
            ckpt_path = paths['checkpoints'] / f'pretrain_pixel_n5_step{step:08d}.pt'
            torch.save({
                'embed': model.embed.state_dict(),
                'pixel_head': model.pixel_head.state_dict(),
                'step': step,
            }, ckpt_path)
            print(f'saved {ckpt_path.name}', flush=True)

    print('Pretrain complete.')


if __name__ == '__main__':
    main()
