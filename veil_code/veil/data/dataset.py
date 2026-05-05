"""Dataset streaming para FineWeb. Produce bloques (contexto + bloque target)."""
from typing import Iterator

import torch
from torch.utils.data import IterableDataset
from datasets import load_dataset

from .tokenizer import get_tokenizer, EOS_TOKEN_ID
from .render import render_text_to_array, canvas_width_for_n, CHAR_H


class FineWebBlockDataset(IterableDataset):
    """Stream de FineWeb tokenizado en chunks de longitud fija.

    Cada item tiene:
      - context_ids: (context_len,) tokens previos
      - target_ids: (n,) tokens del bloque a generar
      - target_image: (1, H, W) imagen renderizada del bloque target
    """

    def __init__(
        self,
        n: int,
        context_len: int,
        split: str = 'train',
        subset: str = 'sample-10BT',
        seed: int = 42,
        buffer_size: int = 1000,
        invert_render: bool = False,
    ):
        self.n = n
        self.context_len = context_len
        self.split = split
        self.subset = subset
        self.seed = seed
        self.buffer_size = buffer_size
        self.invert_render = invert_render
        self.tokenizer = get_tokenizer()
        self.canvas_w = canvas_width_for_n(n)

    def _stream_tokens(self) -> Iterator[int]:
        """Itera tokens de FineWeb sin descargar todo."""
        ds = load_dataset(
            'HuggingFaceFW/fineweb',
            name=self.subset,
            split=self.split,
            streaming=True,
        )
        ds = ds.shuffle(seed=self.seed, buffer_size=self.buffer_size)
        for example in ds:
            text = example['text']
            ids = self.tokenizer.encode(text)
            for tid in ids:
                yield tid
            yield EOS_TOKEN_ID

    def __iter__(self):
        chunk_len = self.context_len + self.n
        buf: list[int] = []

        for tid in self._stream_tokens():
            buf.append(tid)
            if len(buf) >= chunk_len:
                context_ids = buf[: self.context_len]
                target_ids = buf[self.context_len : chunk_len]

                target_text = self.tokenizer.decode(target_ids, skip_special_tokens=False)
                img_arr = render_text_to_array(target_text, self.n, invert=self.invert_render)
                img_tensor = torch.from_numpy(img_arr).float().unsqueeze(0) / 255.0

                yield {
                    'context_ids': torch.tensor(context_ids, dtype=torch.long),
                    'target_ids': torch.tensor(target_ids, dtype=torch.long),
                    'target_image': img_tensor,
                }

                buf = buf[self.n :]


def collate_blocks(batch: list[dict]) -> dict:
    return {
        'context_ids': torch.stack([b['context_ids'] for b in batch], dim=0),
        'target_ids': torch.stack([b['target_ids'] for b in batch], dim=0),
        'target_image': torch.stack([b['target_image'] for b in batch], dim=0),
    }
