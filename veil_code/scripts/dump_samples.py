"""Genera sample images de cada VEIL config para inspección visual.

Para cada config:
1. Carga checkpoint
2. Toma 1 batch de validation
3. Forward → guarda imagen ground truth, draft, refined (lado a lado)
4. Guarda en samples/<config_name>.png

También guarda texto del ground truth para comparar visualmente.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veil.utils.config import load_config
from veil.utils.env import get_paths, get_device
from veil.data.dataset import FineWebBlockDataset, collate_blocks
from veil.data.tokenizer import get_tokenizer
from veil.models.baselines import build_model
from veil.training.checkpoint import load_checkpoint, find_latest_checkpoint


VEIL_CONFIGS = [
    'configs/veil_10m_n1_nocnn.yaml',
    'configs/veil_10m_n1.yaml',
    'configs/veil_10m_n5_nocnn.yaml',
    'configs/veil_10m_n5.yaml',
    'configs/veil_10m_n20_nocnn.yaml',
    'configs/veil_10m_n20.yaml',
    'configs/veil_10m_n5_imagegpt.yaml',
]

N_SAMPLES = 4


@torch.no_grad()
def dump_one(cfg_path):
    cfg = load_config(ROOT / cfg_path)
    paths = get_paths()
    device = get_device()
    samples_dir = paths['samples']
    samples_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg).to(device)
    ckpt = find_latest_checkpoint(paths['checkpoints'], cfg.config_name)
    assert ckpt is not None, f'no ckpt for {cfg.config_name}'
    load_checkpoint(ckpt, model, map_location=device)
    model.eval()

    ds = FineWebBlockDataset(
        n=cfg.model.n_blanks,
        context_len=cfg.model.context_len,
        split='train',
        subset=cfg.data.subset,
        seed=cfg.data.seed + 11111,
    )
    loader = DataLoader(ds, batch_size=N_SAMPLES, collate_fn=collate_blocks)
    batch = next(iter(loader))

    ctx = batch['context_ids'].to(device)
    target_img = batch['target_image']
    target_ids = batch['target_ids']

    out = model(ctx)
    draft = out.draft_image.cpu().clamp(0, 1)
    refined_attr = getattr(out, 'refined_image', None)
    refined = refined_attr.cpu().clamp(0, 1) if refined_attr is not None else None

    tok = get_tokenizer()
    H = target_img.shape[2]
    W = target_img.shape[3]

    # Stack: [GT, draft, refined?] vertically per sample, samples horizontally
    rows_per_sample = 3 if refined is not None else 2
    big_h = H * rows_per_sample * N_SAMPLES + 8 * (N_SAMPLES - 1)
    big_w = W
    canvas = np.full((big_h, big_w), 200, dtype=np.uint8)

    texts = []
    for i in range(N_SAMPLES):
        gt_arr = (target_img[i, 0].numpy() * 255).astype(np.uint8)
        draft_arr = (draft[i, 0].numpy() * 255).astype(np.uint8)
        y0 = i * (rows_per_sample * H + 8)
        canvas[y0 : y0 + H, :] = gt_arr
        canvas[y0 + H : y0 + 2 * H, :] = draft_arr
        if refined is not None:
            ref_arr = (refined[i, 0].numpy() * 255).astype(np.uint8)
            canvas[y0 + 2 * H : y0 + 3 * H, :] = ref_arr
        gt_text = tok.decode(target_ids[i].tolist())
        texts.append(gt_text)

    out_path = samples_dir / f'{cfg.config_name}.png'
    Image.fromarray(canvas, mode='L').save(out_path)
    print(f'{cfg.config_name}: {out_path}')

    txt_path = samples_dir / f'{cfg.config_name}.txt'
    with open(txt_path, 'w') as f:
        f.write(f'config: {cfg.config_name}\n')
        f.write(f'n_blanks: {cfg.model.n_blanks}\n')
        f.write(f'canvas: {H}x{W}\n')
        f.write(f'use_cnn: {cfg.model.get("use_cnn", "n/a")}\n\n')
        f.write('Layout per sample (top to bottom): GROUND_TRUTH, DRAFT, REFINED (if CNN)\n\n')
        for i, t in enumerate(texts):
            f.write(f'Sample {i}: {t!r}\n')
    print(f'  text: {txt_path}')

    pixel_min = float(draft.min())
    pixel_max = float(draft.max())
    pixel_mean = float(draft.mean())
    print(f'  draft pixel stats: min={pixel_min:.3f} max={pixel_max:.3f} mean={pixel_mean:.3f}')


def main():
    for cfg_path in VEIL_CONFIGS:
        try:
            dump_one(cfg_path)
        except Exception as e:
            print(f'FAIL {cfg_path}: {e}')
            import traceback; traceback.print_exc()


if __name__ == '__main__':
    main()
