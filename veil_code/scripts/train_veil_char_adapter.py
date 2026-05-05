"""TEST FINAL — VEIL char con ADAPTER MLP entre transformer y pixel head.

El adapter (Linear → GELU → Linear) traduce de "espacio del transformer"
(LayerNorm output, semántica lingüística) a "espacio del embedding pre-entrenado"
(visual identity space que pixel_head espera).

Esto es el patrón estándar en visión cuando se conectan módulos pre-entrenados.

Setup N=1 primero (test decisivo):
- transformer.tok_embed: TRAINABLE (libertad para representación lingüística)
- pixel_input_ln + pixel_head: frozen (los pretrained)
- render_adapter: trainable (puente entre dos espacios)
- OCR: frozen (loss diferenciable)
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
    FineWebCharBlockDataset, collate_char_blocks,
    CHAR_VOCAB, CHAR_W, CHAR_H,
)
from veil.models.veil_char import VEILCharModel
from veil.models.char_ocr import CharOCR


N = 1  # test decisivo
CONTEXT_LEN = 256
HIDDEN = 256
LAYERS = 6
HEADS = 8
FFN = 1024
BATCH = 64
STEPS = 2500
WARMUP = 150
LR = 6e-4
WEIGHT_DECAY = 0.1

LAMBDA_OCR = 2.0
LAMBDA_PIX = 0.5

LOG_EVERY = 25
CKPT_EVERY = 500
RUN_NAME = 'veil_char_adapter_n1'
PRETRAIN_PIXEL = '/root/veil_code/checkpoints/char_pretrain_n1.pt'
PRETRAIN_OCR = '/root/veil_code/checkpoints/char_ocr_n1.pt'


class VEILCharAdapter(nn.Module):
    """VEIL char + adapter MLP entre blank_hidden y pixel_head."""

    def __init__(self, base_model: VEILCharModel, hidden: int = HIDDEN):
        super().__init__()
        self.base = base_model
        self.render_adapter = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Linear(hidden * 2, hidden),
        )
        for layer in self.render_adapter:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)

    def forward(self, ctx):
        blank_h = self.base.transformer(ctx)
        adapted = self.render_adapter(blank_h)
        img = self.base.pixel_head(self.base.pixel_input_ln(adapted))
        return img, blank_h, adapted


def weighted_mse(pred, target, w=20.0):
    weights = 1.0 + (w - 1.0) * (1.0 - target)
    return (weights * (pred - target) ** 2).mean()


def dump_samples(model, ocr, device, out_path):
    model.eval()
    ds = FineWebCharBlockDataset(n=N, context_len=CONTEXT_LEN, seed=42 + 11111)
    loader = DataLoader(ds, batch_size=8, collate_fn=collate_char_blocks)
    batch = next(iter(loader))
    ctx = batch['context_ids'].to(device)
    target_img = batch['target_image']
    target_ids = batch['target_ids']

    with torch.no_grad():
        img, _, _ = model(ctx)
        ocr_logits = ocr(img)
        ocr_preds = ocr_logits.argmax(-1).cpu()

    draft = img.cpu().clamp(0, 1)
    H, W = target_img.shape[2], target_img.shape[3]
    canvas = np.full((H * 2 * 8 + 4 * 7, W), 200, dtype=np.uint8)
    rows = []
    for i in range(8):
        y0 = i * (2 * H + 4)
        canvas[y0:y0 + H, :] = (target_img[i, 0].numpy() * 255).astype(np.uint8)
        canvas[y0 + H:y0 + 2 * H, :] = (draft[i, 0].numpy() * 255).astype(np.uint8)
        gt = chr(target_ids[i, 0].item()) if 32 <= target_ids[i, 0].item() < 127 else '.'
        op = chr(ocr_preds[i, 0].item()) if 32 <= ocr_preds[i, 0].item() < 127 else '.'
        rows.append(f'GT={gt!r} OCR={op!r}')

    Image.fromarray(canvas, 'L').save(out_path)
    model.train()
    return rows


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    samples_dir = Path('/root/veil_code/samples')
    ckpt_dir = Path('/root/veil_code/checkpoints')

    base = VEILCharModel(
        n_blanks=N, context_len=CONTEXT_LEN,
        n_layers=LAYERS, hidden_size=HIDDEN, n_heads=HEADS, ffn_dim=FFN,
        use_vocab_head=False, pretrained_pixel_path=Path(PRETRAIN_PIXEL),
    )
    model = VEILCharAdapter(base).to(device)

    # Freeze pretrained components
    for p in model.base.pixel_head.parameters():
        p.requires_grad = False
    for p in model.base.pixel_input_ln.parameters():
        p.requires_grad = False
    # tok_embed FREE (transformer puede aprender representación lingüística)
    print('[adapter] frozen: pixel_head + pixel_input_ln', flush=True)
    print('[adapter] trainable: transformer (incl. tok_embed) + render_adapter', flush=True)

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total: {n_total/1e6:.2f}M | Trainable: {n_trainable/1e6:.2f}M', flush=True)

    ocr = CharOCR(n_blanks=N).to(device)
    ocr_state = torch.load(PRETRAIN_OCR, map_location=device, weights_only=False)
    ocr.load_state_dict(ocr_state['ocr'])
    for p in ocr.parameters():
        p.requires_grad = False
    ocr.eval()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)

    def lr_lambda(step):
        if step < WARMUP:
            return step / max(1, WARMUP)
        progress = (step - WARMUP) / max(1, STEPS - WARMUP)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = LambdaLR(optimizer, lr_lambda)

    ds = FineWebCharBlockDataset(n=N, context_len=CONTEXT_LEN, seed=42)
    loader = DataLoader(ds, batch_size=BATCH, collate_fn=collate_char_blocks, num_workers=0)
    iterator = iter(loader)

    model.train()
    t0 = time.time()
    for step in range(1, STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader); batch = next(iterator)

        ctx = batch['context_ids'].to(device)
        target_ids = batch['target_ids'].to(device)
        target_img = batch['target_image'].to(device)

        img, blank_h, adapted = model(ctx)
        ocr_logits = ocr(img)
        B, Nb, V = ocr_logits.shape
        ocr_loss = F.cross_entropy(ocr_logits.reshape(B * Nb, V), target_ids.reshape(B * Nb))
        pix_loss = weighted_mse(img, target_img, 20.0)

        loss = LAMBDA_OCR * ocr_loss + LAMBDA_PIX * pix_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if step % LOG_EVERY == 0:
            elapsed = time.time() - t0
            sps = LOG_EVERY / elapsed
            t0 = time.time()
            with torch.no_grad():
                ocr_acc = (ocr_logits.argmax(-1) == target_ids).float().mean().item()
            print(
                f'step {step}/{STEPS} | total {loss.item():.4f} | ocr {ocr_loss.item():.4f} (acc {ocr_acc:.3f}) | '
                f'pix {pix_loss.item():.4f} | sps {sps:.2f}',
                flush=True,
            )

        if step % CKPT_EVERY == 0 or step == STEPS:
            ckpt_path = ckpt_dir / f'{RUN_NAME}_step{step:08d}.pt'
            torch.save({'model': model.state_dict(), 'step': step}, ckpt_path)
            sample_path = samples_dir / f'{RUN_NAME}_step{step:08d}.png'
            rows = dump_samples(model, ocr, device, sample_path)
            print(f'saved {ckpt_path.name}', flush=True)
            for r in rows:
                print(f'  {r}', flush=True)

    print('Training complete.')


if __name__ == '__main__':
    main()
