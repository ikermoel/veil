"""Pre-train del pixel head a nivel CARÁCTER (vocab ~128 ASCII).

Mucho más simple que BPE: el modelo solo memoriza ~128 plantillas de glifo, no
50,257. Alineación 1:1 char-slot, sin truncación, sin padding ambiguo.

Modelo: char_id -> embedding (256-dim) -> pixel_head -> imagen (1, 32, 16)
Loss: weighted MSE (text_weight=20)

Output: checkpoint con embed + pixel_head, además de samples PNG para inspeccionar.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from PIL import Image, ImageDraw, ImageFont
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# === Config ===
CHAR_VOCAB = 128
CHAR_W = 16
CHAR_H = 32
N_BLANKS = 5
HIDDEN = 256
BATCH = 128
STEPS = 2500
WARMUP = 150
LR = 6e-4
WEIGHT_DECAY = 0.1
TEXT_WEIGHT = 20.0
LOG_EVERY = 25
CKPT_EVERY = 500
PRETRAIN_NAME = 'char_pretrain_n5'


def find_font():
    candidates = [
        '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
        '/Library/Fonts/DejaVuSansMono.ttf',
        'DejaVuSansMono.ttf',
    ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, CHAR_H)
        except (OSError, IOError):
            continue
    raise FileNotFoundError('DejaVuSansMono.ttf no encontrada')


def render_chars(char_ids, font):
    """Renderiza N chars en imagen (CHAR_H, N*CHAR_W) negro sobre blanco."""
    img = Image.new('L', (N_BLANKS * CHAR_W, CHAR_H), 255)
    draw = ImageDraw.Draw(img)
    for i, cid in enumerate(char_ids):
        ch = chr(cid) if 32 <= cid < 127 else ' '
        draw.text((i * CHAR_W, 0), ch, fill=0, font=font)
    return np.asarray(img, dtype=np.uint8)


class CharDataset(IterableDataset):
    def __iter__(self):
        font = find_font()
        ds = load_dataset('HuggingFaceFW/fineweb', name='sample-10BT', split='train', streaming=True)
        ds = ds.shuffle(seed=42, buffer_size=1000)
        for ex in ds:
            text = ex['text']
            text = ''.join(c if 32 <= ord(c) < 127 else ' ' for c in text)
            for i in range(0, len(text) - N_BLANKS, N_BLANKS):
                chunk = text[i:i + N_BLANKS]
                ids = [ord(c) for c in chunk]
                img = render_chars(ids, font)
                yield {
                    'ids': torch.tensor(ids, dtype=torch.long),
                    'img': torch.from_numpy(img.copy()).float().unsqueeze(0) / 255.0,
                }


def collate(batch):
    return {
        'ids': torch.stack([b['ids'] for b in batch]),
        'img': torch.stack([b['img'] for b in batch]),
    }


class CharPixelHead(nn.Module):
    """Pixel head char-aligned: cada slot es exactamente CHAR_W = 16 px."""

    def __init__(self, hidden: int = HIDDEN, base_channels: int = 64):
        super().__init__()
        self.h_lo = CHAR_H // 8  # 4
        self.w_lo = CHAR_W // 8  # 2
        self.proj = nn.Linear(hidden, base_channels * self.h_lo * self.w_lo)
        c = base_channels
        self.up = nn.Sequential(
            nn.ConvTranspose2d(c, c // 2, 4, 2, 1),
            nn.GELU(),
            nn.ConvTranspose2d(c // 2, c // 4, 4, 2, 1),
            nn.GELU(),
            nn.ConvTranspose2d(c // 4, 1, 4, 2, 1),
            nn.Sigmoid(),
        )
        self.base_channels = base_channels

    def forward(self, hidden):
        B, N, H = hidden.shape
        x = self.proj(hidden.reshape(B * N, H))
        x = x.reshape(B * N, self.base_channels, self.h_lo, self.w_lo)
        slices = self.up(x)
        slices = slices.reshape(B, N, 1, CHAR_H, CHAR_W)
        return slices.permute(0, 2, 3, 1, 4).reshape(B, 1, CHAR_H, N * CHAR_W)


class CharRendererModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(CHAR_VOCAB, HIDDEN)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.ln = nn.LayerNorm(HIDDEN)
        self.pixel_head = CharPixelHead()

    def forward(self, char_ids):
        return self.pixel_head(self.ln(self.embed(char_ids)))


def weighted_mse(pred, target, w=TEXT_WEIGHT):
    weights = 1.0 + (w - 1.0) * (1.0 - target)
    return (weights * (pred - target) ** 2).mean()


def dump_samples(model, device, font, out_path):
    """Genera 4 samples y guarda PNG con GT vs predicción."""
    model.eval()
    test_strings = ['hello', 'world', 'abcde', 'The c']
    canvas = np.full((CHAR_H * 2 * 4 + 4 * 3, N_BLANKS * CHAR_W), 200, dtype=np.uint8)
    with torch.no_grad():
        for i, s in enumerate(test_strings):
            ids = [ord(c) for c in s[:N_BLANKS].ljust(N_BLANKS)]
            gt_img = render_chars(ids, font)
            id_tensor = torch.tensor([ids], dtype=torch.long, device=device)
            pred = model(id_tensor)[0, 0].clamp(0, 1).cpu().numpy()
            pred_img = (pred * 255).astype(np.uint8)
            y0 = i * (2 * CHAR_H + 4)
            canvas[y0:y0 + CHAR_H, :] = gt_img
            canvas[y0 + CHAR_H:y0 + 2 * CHAR_H, :] = pred_img
    Image.fromarray(canvas, 'L').save(out_path)
    model.train()


def main():
    import math
    from torch.optim.lr_scheduler import LambdaLR

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    samples_dir = Path('/root/veil_code/samples')
    samples_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path('/root/veil_code/checkpoints')
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = CharRendererModel().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Char pretrain model: {n_params / 1e6:.2f}M params')
    print(f'  embed: {sum(p.numel() for p in model.embed.parameters()) / 1e3:.1f}K')
    print(f'  pixel_head: {sum(p.numel() for p in model.pixel_head.parameters()) / 1e3:.1f}K')

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)

    def lr_lambda(step):
        if step < WARMUP:
            return step / max(1, WARMUP)
        progress = (step - WARMUP) / max(1, STEPS - WARMUP)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = LambdaLR(optimizer, lr_lambda)

    font = find_font()
    ds = CharDataset()
    loader = DataLoader(ds, batch_size=BATCH, collate_fn=collate, num_workers=0)
    iterator = iter(loader)

    model.train()
    t0 = time.time()
    for step in range(1, STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        ids = batch['ids'].to(device)
        img = batch['img'].to(device)

        pred = model(ids)
        loss = weighted_mse(pred, img)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % LOG_EVERY == 0:
            elapsed = time.time() - t0
            sps = LOG_EVERY / elapsed
            t0 = time.time()
            print(f'step {step}/{STEPS} | loss {loss.item():.4f} | sps {sps:.2f}', flush=True)

        if step % CKPT_EVERY == 0 or step == STEPS:
            ckpt_path = ckpt_dir / f'{PRETRAIN_NAME}_step{step:08d}.pt'
            torch.save({
                'embed': model.embed.state_dict(),
                'ln': model.ln.state_dict(),
                'pixel_head': model.pixel_head.state_dict(),
                'step': step,
            }, ckpt_path)
            sample_path = samples_dir / f'{PRETRAIN_NAME}_step{step:08d}.png'
            dump_samples(model, device, font, sample_path)
            print(f'saved {ckpt_path.name} + {sample_path.name}', flush=True)

    print('Pretrain complete.')


if __name__ == '__main__':
    main()
