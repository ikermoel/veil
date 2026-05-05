"""VEIL char-level con OCR loss diferenciable.

Loss principal: CE entre `ocr(generated_image)` y target_chars.
Esto fuerza al modelo a generar imágenes que el OCR pueda leer como chars
correctos — una loss semántica, no pixel-by-pixel.

OCR es un CNN char-classifier pre-entrenado en (render, char) y FROZEN.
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


# === Config ===
N_BLANKS = 5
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

LAMBDA_OCR = 2.0      # OCR loss diferenciable (la importante)
LAMBDA_PIX = 0.5      # pixel weighted MSE (signal extra)
LAMBDA_ALIGN = 1.0    # alignment con embedding pre-entrenado

LOG_EVERY = 25
CKPT_EVERY = 500
RUN_NAME = 'veil_char_ocr_n5'
PRETRAIN_PIXEL_CKPT = '/root/veil_code/checkpoints/char_pretrain_n5_step00002500.pt'
PRETRAIN_OCR_CKPT = '/root/veil_code/checkpoints/char_ocr_n5.pt'


def weighted_mse(pred, target, w=20.0):
    weights = 1.0 + (w - 1.0) * (1.0 - target)
    return (weights * (pred - target) ** 2).mean()


def dump_samples(model, ocr, device, out_path):
    model.eval()
    ds = FineWebCharBlockDataset(n=N_BLANKS, context_len=CONTEXT_LEN, seed=42 + 11111)
    loader = DataLoader(ds, batch_size=4, collate_fn=collate_char_blocks)
    batch = next(iter(loader))
    ctx = batch['context_ids'].to(device)
    target_img = batch['target_image']
    target_ids = batch['target_ids']

    with torch.no_grad():
        out = model(ctx)
        ocr_logits = ocr(out.draft_image)
        ocr_preds = ocr_logits.argmax(-1).cpu()

    draft = out.draft_image.cpu().clamp(0, 1)
    H, W = target_img.shape[2], target_img.shape[3]
    canvas = np.full((H * 2 * 4 + 4 * 3, W), 200, dtype=np.uint8)
    rows = []
    for i in range(4):
        y0 = i * (2 * H + 4)
        canvas[y0:y0 + H, :] = (target_img[i, 0].numpy() * 255).astype(np.uint8)
        canvas[y0 + H:y0 + 2 * H, :] = (draft[i, 0].numpy() * 255).astype(np.uint8)
        gt_text = ''.join(chr(t) if 32 <= t < 127 else '.' for t in target_ids[i].tolist())
        ocr_text = ''.join(chr(t.item()) if 32 <= t.item() < 127 else '.' for t in ocr_preds[i])
        rows.append(f'GT={gt_text!r} OCR={ocr_text!r}')

    Image.fromarray(canvas, 'L').save(out_path)
    model.train()
    return rows


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    samples_dir = Path('/root/veil_code/samples')
    ckpt_dir = Path('/root/veil_code/checkpoints')

    pretrain_path = Path(PRETRAIN_PIXEL_CKPT) if Path(PRETRAIN_PIXEL_CKPT).exists() else None
    model = VEILCharModel(
        n_blanks=N_BLANKS, context_len=CONTEXT_LEN,
        n_layers=LAYERS, hidden_size=HIDDEN, n_heads=HEADS, ffn_dim=FFN,
        use_vocab_head=False, pretrained_pixel_path=pretrain_path,
    ).to(device)

    for p in model.pixel_head.parameters():
        p.requires_grad = False
    for p in model.pixel_input_ln.parameters():
        p.requires_grad = False
    model.transformer.tok_embed.weight.requires_grad = False
    print('[veil_char] frozen: pixel_head + pixel_input_ln + tok_embed', flush=True)

    print('Params:', {k: f'{v/1e6:.2f}M' for k, v in model.num_params().items()})

    ocr = CharOCR(n_blanks=N_BLANKS).to(device)
    ocr_state = torch.load(PRETRAIN_OCR_CKPT, map_location=device, weights_only=False)
    ocr.load_state_dict(ocr_state['ocr'])
    for p in ocr.parameters():
        p.requires_grad = False
    ocr.eval()
    print(f'[ocr] loaded frozen OCR from {PRETRAIN_OCR_CKPT}', flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f'Trainable: {sum(p.numel() for p in trainable)/1e6:.2f}M', flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)

    def lr_lambda(step):
        if step < WARMUP:
            return step / max(1, WARMUP)
        progress = (step - WARMUP) / max(1, STEPS - WARMUP)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = LambdaLR(optimizer, lr_lambda)

    ds = FineWebCharBlockDataset(n=N_BLANKS, context_len=CONTEXT_LEN, seed=42)
    loader = DataLoader(ds, batch_size=BATCH, collate_fn=collate_char_blocks, num_workers=0)
    iterator = iter(loader)

    model.train()
    t0 = time.time()
    for step in range(1, STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        ctx = batch['context_ids'].to(device)
        target_ids = batch['target_ids'].to(device)
        target_img = batch['target_image'].to(device)

        out = model(ctx)
        ocr_logits = ocr(out.draft_image)
        B, N, V = ocr_logits.shape
        ocr_loss = F.cross_entropy(ocr_logits.reshape(B * N, V), target_ids.reshape(B * N))

        pix_loss = weighted_mse(out.draft_image, target_img, 20.0)
        with torch.no_grad():
            target_embeds = model.pixel_input_ln(model.transformer.tok_embed(target_ids))
        align_loss = F.mse_loss(out.blank_hiddens, target_embeds)

        loss = LAMBDA_OCR * ocr_loss + LAMBDA_PIX * pix_loss + LAMBDA_ALIGN * align_loss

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
                f'pix {pix_loss.item():.4f} | align {align_loss.item():.4f} | sps {sps:.2f}',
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
