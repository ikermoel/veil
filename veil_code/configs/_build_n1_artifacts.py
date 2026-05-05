"""Pre-entrena pixel head y OCR para N=1 char-level (test decisivo).

Si N=1 con todos los componentes pre-entrenados + alignment produce
chars legibles, parallel decoding ES el problema raíz.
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
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.data.char_render import (
    FineWebCharBlockDataset, collate_char_blocks, render_chars_to_array,
    CHAR_VOCAB, CHAR_W, CHAR_H,
)
from veil.models.veil_char import VEILCharModel, CharPixelHead
from veil.models.char_ocr import CharOCR


N = 1
HIDDEN = 256
BATCH = 128
PRETRAIN_STEPS = 1500
OCR_STEPS = 1000


def pretrain_pixel_n1():
    device = torch.device('cuda')

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(CHAR_VOCAB, HIDDEN)
            nn.init.normal_(self.embed.weight, std=0.02)
            self.ln = nn.LayerNorm(HIDDEN)
            self.pixel_head = CharPixelHead(hidden=HIDDEN, base_channels=64)

        def forward(self, ids):
            return self.pixel_head(self.ln(self.embed(ids)))

    model = M().to(device)
    print(f'pixel pretrain N=1: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params')
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.1)
    ds = FineWebCharBlockDataset(n=N, context_len=64, seed=42)
    loader = DataLoader(ds, batch_size=BATCH, collate_fn=collate_char_blocks, num_workers=0)
    iterator = iter(loader)
    t0 = time.time()
    for step in range(1, PRETRAIN_STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader); batch = next(iterator)
        ids = batch['target_ids'].to(device)
        img = batch['target_image'].to(device)
        pred = model(ids)
        weights = 1.0 + 19.0 * (1.0 - img)
        loss = (weights * (pred - img) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f'  pixel step {step}/{PRETRAIN_STEPS} | loss {loss.item():.4f} | {step/(time.time()-t0):.1f} sps', flush=True)

    torch.save({
        'embed': model.embed.state_dict(),
        'ln': model.ln.state_dict(),
        'pixel_head': model.pixel_head.state_dict(),
    }, '/root/veil_code/checkpoints/char_pretrain_n1.pt')
    print('saved pixel pretrain N=1')


def pretrain_ocr_n1():
    device = torch.device('cuda')
    ocr = CharOCR(n_blanks=N).to(device)
    print(f'ocr pretrain N=1: {sum(p.numel() for p in ocr.parameters())/1e3:.1f}K params')
    optimizer = torch.optim.AdamW(ocr.parameters(), lr=1e-3)
    ds = FineWebCharBlockDataset(n=N, context_len=64, seed=42)
    loader = DataLoader(ds, batch_size=BATCH, collate_fn=collate_char_blocks, num_workers=0)
    iterator = iter(loader)
    for step in range(1, OCR_STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader); batch = next(iterator)
        img = batch['target_image'].to(device)
        ids = batch['target_ids'].to(device)
        logits = ocr(img)
        loss = F.cross_entropy(logits.reshape(-1, CHAR_VOCAB), ids.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            with torch.no_grad():
                acc = (logits.argmax(-1) == ids).float().mean().item()
            print(f'  ocr step {step}/{OCR_STEPS} | loss {loss.item():.4f} | acc {acc:.3f}', flush=True)

    torch.save({'ocr': ocr.state_dict(), 'n_blanks': N},
               '/root/veil_code/checkpoints/char_ocr_n1.pt')
    print('saved ocr pretrain N=1')


if __name__ == '__main__':
    pretrain_pixel_n1()
    pretrain_ocr_n1()
