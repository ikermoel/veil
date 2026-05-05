"""Renderizado y dataset char-level.

Char vocabulario: 128 (ASCII). Cada char en un slot de exactamente CHAR_W=16 px.
Sin truncación, sin alineación ambigua.
"""
from functools import lru_cache
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import IterableDataset
from PIL import Image, ImageDraw, ImageFont
from datasets import load_dataset


CHAR_VOCAB = 128
CHAR_W = 16
CHAR_H = 32


@lru_cache(maxsize=4)
def _font(size: int = CHAR_H):
    candidates = [
        '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
        '/Library/Fonts/DejaVuSansMono.ttf',
        'DejaVuSansMono.ttf',
    ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except (OSError, IOError):
            continue
    raise FileNotFoundError('DejaVuSansMono.ttf')


def render_chars_to_array(char_ids: list[int], n: int) -> np.ndarray:
    """Renderiza N chars en (CHAR_H, n*CHAR_W). Negro sobre blanco."""
    width = n * CHAR_W
    img = Image.new('L', (width, CHAR_H), 255)
    draw = ImageDraw.Draw(img)
    font = _font(CHAR_H)
    for i, cid in enumerate(char_ids):
        ch = chr(cid) if 32 <= cid < 127 else ' '
        draw.text((i * CHAR_W, 0), ch, fill=0, font=font)
    return np.asarray(img, dtype=np.uint8)


def ascii_filter(text: str) -> str:
    return ''.join(c if 32 <= ord(c) < 127 else ' ' for c in text)


class FineWebCharBlockDataset(IterableDataset):
    """Stream char-level desde FineWeb. Produce (context_ids, target_ids, target_image)."""

    def __init__(self, n: int, context_len: int, split: str = 'train',
                 subset: str = 'sample-10BT', seed: int = 42, buffer_size: int = 1000):
        self.n = n
        self.context_len = context_len
        self.split = split
        self.subset = subset
        self.seed = seed
        self.buffer_size = buffer_size

    def __iter__(self):
        ds = load_dataset('HuggingFaceFW/fineweb', name=self.subset, split=self.split, streaming=True)
        ds = ds.shuffle(seed=self.seed, buffer_size=self.buffer_size)
        chunk_len = self.context_len + self.n
        buf: list[int] = []

        for example in ds:
            text = ascii_filter(example['text'])
            for c in text:
                buf.append(ord(c))
            buf.append(32)  # separador (espacio)

            while len(buf) >= chunk_len:
                context_ids = buf[: self.context_len]
                target_ids = buf[self.context_len : chunk_len]
                img_arr = render_chars_to_array(target_ids, self.n)
                yield {
                    'context_ids': torch.tensor(context_ids, dtype=torch.long),
                    'target_ids': torch.tensor(target_ids, dtype=torch.long),
                    'target_image': torch.from_numpy(img_arr.copy()).float().unsqueeze(0) / 255.0,
                }
                buf = buf[self.n:]


def collate_char_blocks(batch):
    return {
        'context_ids': torch.stack([b['context_ids'] for b in batch]),
        'target_ids': torch.stack([b['target_ids'] for b in batch]),
        'target_image': torch.stack([b['target_image'] for b in batch]),
    }
