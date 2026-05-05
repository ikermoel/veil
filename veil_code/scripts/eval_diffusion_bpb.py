"""Eval BPB del Diffusion VEIL via OCR (Tesseract).

Para cada batch de validation:
1. Genera imagen con DDIM sampling
2. OCR la imagen → texto predicho
3. Compara contra ground truth char por char
4. Computa BPB: correct → 0 bits surprise, wrong → log2(128) bits surprise (random)
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image
import pytesseract

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.data.char_render import (
    FineWebCharBlockDataset, collate_char_blocks, CHAR_VOCAB, CHAR_W, CHAR_H,
)
from scripts.train_diffusion_veil import (
    DiffusionVEIL, cosine_beta_schedule, ddim_sample,
    N_BLANKS, CONTEXT_LEN, T_TRAIN, K_INFER,
)


CKPT = '/root/veil_code/checkpoints/diffusion_veil_n10_long_step00025000.pt'
MAX_BATCHES = 20
BATCH = 32


def ocr_image(img_arr_uint8):
    pil = Image.fromarray(img_arr_uint8, mode='L')
    pil = pil.resize((pil.width * 2, pil.height * 2), Image.LANCZOS)
    text = pytesseract.image_to_string(pil, config='--psm 7')
    return text.strip()


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = DiffusionVEIL().to(device)
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(state['model'])
    model.eval()
    print(f'loaded {CKPT}', flush=True)

    betas = cosine_beta_schedule(T_TRAIN).to(device)
    alphas_cumprod = torch.cumprod(1 - betas, dim=0)
    schedule = {'T': T_TRAIN, 'betas': betas, 'alphas_cumprod': alphas_cumprod}

    ds = FineWebCharBlockDataset(n=N_BLANKS, context_len=CONTEXT_LEN, seed=42 + 99999)
    loader = DataLoader(ds, batch_size=BATCH, collate_fn=collate_char_blocks, num_workers=0)

    log_p_random = math.log(CHAR_VOCAB)
    total_correct = 0
    total_chars = 0
    total_bytes = 0
    total_nll = 0.0

    examples_shown = 0
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= MAX_BATCHES:
            break
        ctx = batch['context_ids'].to(device)
        target_ids = batch['target_ids']

        pred_imgs = ddim_sample(model, ctx, K_INFER, schedule, device).cpu()

        for b in range(pred_imgs.shape[0]):
            arr = (pred_imgs[b, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
            ocr_text = ocr_image(arr)
            target_text = ''.join(chr(t) if 32 <= t < 127 else ' ' for t in target_ids[b].tolist())

            for i in range(N_BLANKS):
                target_char = target_text[i] if i < len(target_text) else ' '
                pred_char = ocr_text[i] if i < len(ocr_text) else ''

                if pred_char == target_char:
                    total_correct += 1
                    total_nll += 0.0
                else:
                    total_nll += log_p_random

                total_chars += 1
                total_bytes += len(target_char.encode('utf-8'))

            if examples_shown < 6:
                print(f'  GT={target_text!r}   OCR={ocr_text!r}', flush=True)
                examples_shown += 1

        if batch_idx % 5 == 0:
            acc = total_correct / max(1, total_chars)
            print(f'batch {batch_idx}/{MAX_BATCHES} | chars {total_chars} | acc {acc:.3f}', flush=True)

    bits_per_char = (total_nll / math.log(2)) / total_chars
    bpb = (total_nll / math.log(2)) / total_bytes if total_bytes > 0 else float('nan')
    accuracy = total_correct / total_chars

    print('\n=== Diffusion VEIL N=10 Eval ===')
    print(f'Total chars evaluated: {total_chars}')
    print(f'OCR accuracy: {accuracy:.4f}')
    print(f'Bits per char: {bits_per_char:.4f}')
    print(f'BPB: {bpb:.4f}')


if __name__ == '__main__':
    main()
