"""Pre-entrena CharOCR en renders supervisados (image -> char_ids).

Tarea trivial: clasificar 128 chars desde slots de 32x16 px.
Debería converger a >95% accuracy en pocos cientos de steps.
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.data.char_render import FineWebCharBlockDataset, collate_char_blocks, CHAR_VOCAB
from veil.models.char_ocr import CharOCR


N_BLANKS = 5
BATCH = 128
STEPS = 1500
LR = 1e-3
LOG_EVERY = 25
CKPT_PATH = '/root/veil_code/checkpoints/char_ocr_n5.pt'


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ocr = CharOCR(n_blanks=N_BLANKS).to(device)
    n_params = sum(p.numel() for p in ocr.parameters())
    print(f'CharOCR: {n_params/1e3:.1f}K params')

    optimizer = torch.optim.AdamW(ocr.parameters(), lr=LR, weight_decay=0.01)
    ds = FineWebCharBlockDataset(n=N_BLANKS, context_len=64, seed=42)
    loader = DataLoader(ds, batch_size=BATCH, collate_fn=collate_char_blocks, num_workers=0)
    iterator = iter(loader)

    ocr.train()
    t0 = time.time()
    for step in range(1, STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        img = batch['target_image'].to(device)
        ids = batch['target_ids'].to(device)

        logits = ocr(img)
        B, N, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * N, V), ids.reshape(B * N))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % LOG_EVERY == 0:
            elapsed = time.time() - t0
            sps = LOG_EVERY / elapsed
            t0 = time.time()
            with torch.no_grad():
                acc = (logits.argmax(-1) == ids).float().mean().item()
            print(f'step {step}/{STEPS} | loss {loss.item():.4f} | acc {acc:.3f} | sps {sps:.2f}', flush=True)

    torch.save({'ocr': ocr.state_dict(), 'n_blanks': N_BLANKS}, CKPT_PATH)
    print(f'saved {CKPT_PATH}')


if __name__ == '__main__':
    main()
