"""VEIL char-level: transformer + char-aligned pixel head + (opcional) CNN refiner.

Vocab=128 (ASCII). Slot width = CHAR_W = 16 px. Carga pesos pre-entrenados
del pixel head desde char_pretrain checkpoint.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import TransformerWithBlanks
from ..data.char_render import CHAR_VOCAB, CHAR_W, CHAR_H


class CharPixelHead(nn.Module):
    """Decoder char-aligned: cada slot 16x32 px."""

    def __init__(self, hidden: int = 256, base_channels: int = 64):
        super().__init__()
        self.h_lo = CHAR_H // 8
        self.w_lo = CHAR_W // 8
        self.base_channels = base_channels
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

    def forward(self, blank_hiddens: torch.Tensor) -> torch.Tensor:
        B, N, H = blank_hiddens.shape
        x = self.proj(blank_hiddens.reshape(B * N, H))
        x = x.reshape(B * N, self.base_channels, self.h_lo, self.w_lo)
        slices = self.up(x)
        slices = slices.reshape(B, N, 1, CHAR_H, CHAR_W)
        return slices.permute(0, 2, 3, 1, 4).reshape(B, 1, CHAR_H, N * CHAR_W)


@dataclass
class VEILCharOutput:
    draft_image: torch.Tensor
    refined_image: torch.Tensor | None
    vocab_logits: torch.Tensor | None
    blank_hiddens: torch.Tensor


class VEILCharModel(nn.Module):
    def __init__(
        self,
        n_blanks: int = 5,
        context_len: int = 256,
        n_layers: int = 6,
        hidden_size: int = 256,
        n_heads: int = 8,
        ffn_dim: int = 1024,
        pixel_head_channels: int = 64,
        use_vocab_head: bool = True,
        dropout: float = 0.0,
        pretrained_pixel_path: Path | None = None,
    ):
        super().__init__()
        self.n_blanks = n_blanks

        self.transformer = TransformerWithBlanks(
            vocab_size=CHAR_VOCAB,
            context_len=context_len,
            n_blanks=n_blanks,
            n_layers=n_layers,
            hidden_size=hidden_size,
            n_heads=n_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

        self.pixel_input_ln = nn.LayerNorm(hidden_size)
        self.pixel_head = CharPixelHead(hidden=hidden_size, base_channels=pixel_head_channels)

        if use_vocab_head:
            self.vocab_head = nn.Linear(hidden_size, CHAR_VOCAB, bias=False)
            self.vocab_head.weight = self.transformer.tok_embed.weight
        else:
            self.vocab_head = None

        if pretrained_pixel_path is not None:
            self._load_pretrained(pretrained_pixel_path)

    def _load_pretrained(self, path: Path):
        state = torch.load(path, map_location='cpu', weights_only=False)
        embed_state = state['embed']
        if 'weight' in embed_state:
            self.transformer.tok_embed.weight.data.copy_(embed_state['weight'])
            print(f'[veil_char] loaded char embeddings from {path.name}')
        if 'ln' in state:
            self.pixel_input_ln.load_state_dict(state['ln'])
            print(f'[veil_char] loaded pixel_input_ln from {path.name}')
        ph_state = state['pixel_head']
        self.pixel_head.load_state_dict(ph_state)
        print(f'[veil_char] loaded pixel_head from {path.name}')

    def forward(self, context_ids: torch.Tensor) -> VEILCharOutput:
        blank_hiddens = self.transformer(context_ids)
        draft = self.pixel_head(self.pixel_input_ln(blank_hiddens))
        vocab_logits = self.vocab_head(blank_hiddens) if self.vocab_head is not None else None
        return VEILCharOutput(
            draft_image=draft,
            refined_image=None,
            vocab_logits=vocab_logits,
            blank_hiddens=blank_hiddens,
        )

    def num_params(self) -> dict[str, int]:
        out = {
            'transformer': sum(p.numel() for p in self.transformer.parameters()),
            'pixel_head': sum(p.numel() for p in self.pixel_head.parameters()),
            'vocab_head': sum(p.numel() for p in self.vocab_head.parameters()) if self.vocab_head else 0,
            'cnn': 0,
        }
        out['total'] = sum(out.values())
        return out
