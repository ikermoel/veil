"""OCR-based BPB para VEIL — métrica end-to-end honesta para el paper.

Procedimiento:
1. Para cada bloque de validation: forward del modelo VEIL → imagen refinada
2. OCR (Tesseract en CPU) decodifica imagen → texto
3. Re-tokeniza con GPT-2 BPE → tokens predichos
4. Compara contra ground truth tokens posición por posición
5. Computa BPB asumiendo:
   - p(token correcto) = 1.0 si OCR acierta
   - p(token correcto) = 1/vocab_size (random guess) si OCR falla
6. BPB = sum(-log(p)) / log(2) / total_bytes

Esto refleja calidad end-to-end del sistema completo (transformer + CNN + OCR).
Es la métrica honesta para reportar en el paper porque incluye errores de OCR.

Tesseract por simplicidad y disponibilidad en CPU/ROCm. PaddleOCR en V2.
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from ..data.dataset import FineWebBlockDataset, collate_blocks
from ..data.tokenizer import get_tokenizer, EOS_TOKEN_ID, VOCAB_SIZE
from ..models.baselines import build_model
from ..training.checkpoint import load_checkpoint, find_latest_checkpoint
from ..utils.env import get_paths, get_device


def _ocr_image(img_arr_uint8) -> str:
    """OCR con Tesseract de un ndarray (H, W) uint8.

    Usa PSM 7 (single line of text). Sin whitelist explícita para evitar
    problemas de shlex con quotes en el config string.
    """
    import pytesseract
    from PIL import Image
    pil = Image.fromarray(img_arr_uint8, mode='L')
    text = pytesseract.image_to_string(pil, config='--psm 7')
    return text.strip()


@torch.no_grad()
def compute_ocr_bpb(cfg: DictConfig, ckpt_path: Path | None = None, max_batches: int = 50) -> dict:
    paths = get_paths()
    device = get_device()
    model = build_model(cfg).to(device)

    if ckpt_path is None:
        ckpt_path = find_latest_checkpoint(paths['checkpoints'], cfg.config_name)
    assert ckpt_path is not None, f'No checkpoint para {cfg.config_name}'
    load_checkpoint(ckpt_path, model, map_location=device)
    model.eval()

    print(f'\n=== OCR-BPB: {cfg.config_name} ===')
    print(f'Loaded {ckpt_path.name}')

    ds = FineWebBlockDataset(
        n=cfg.model.n_blanks,
        context_len=cfg.model.context_len,
        split='train',
        subset=cfg.data.subset,
        seed=cfg.data.seed + 11111,
    )
    loader = DataLoader(ds, batch_size=cfg.training.batch_size, collate_fn=collate_blocks, num_workers=0)
    tok = get_tokenizer()

    log_p_random = -math.log(1.0 / VOCAB_SIZE)

    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0
    total_correct = 0

    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        ctx = batch['context_ids'].to(device)
        targets = batch['target_ids']
        out = model(ctx)
        img = out.refined_image if out.refined_image is not None else out.draft_image

        for b in range(img.shape[0]):
            single = img[b]
            arr = (single.squeeze(0).clamp(0, 1).float().cpu().numpy() * 255).astype(np.uint8)
            ocr_text = _ocr_image(arr)
            ocr_ids = tok.encode(ocr_text)[: cfg.model.n_blanks]
            if len(ocr_ids) < cfg.model.n_blanks:
                ocr_ids = ocr_ids + [EOS_TOKEN_ID] * (cfg.model.n_blanks - len(ocr_ids))

            target_ids_b = targets[b].tolist()
            for i in range(cfg.model.n_blanks):
                if ocr_ids[i] == target_ids_b[i]:
                    total_nll += 0.0
                    total_correct += 1
                else:
                    total_nll += log_p_random

            total_tokens += cfg.model.n_blanks
            total_bytes += len(tok.decode(target_ids_b).encode('utf-8'))

        if batch_idx % 5 == 0:
            acc = total_correct / max(1, total_tokens)
            print(f'  batch {batch_idx}/{max_batches} | tokens {total_tokens} | acc {acc:.3f}')

    bits_per_token = (total_nll / math.log(2)) / total_tokens
    bpb = (total_nll / math.log(2)) / total_bytes if total_bytes > 0 else float('nan')
    accuracy = total_correct / total_tokens

    return {
        'config': cfg.config_name,
        'method': 'ocr',
        'tokens': total_tokens,
        'bytes': total_bytes,
        'bits_per_token': bits_per_token,
        'bpb': bpb,
        'token_accuracy': accuracy,
    }
