"""VEIL con pixel-level CE (Image-GPT style).

Diferencia clave vs VEIL normal:
- Pixel head produce 256 logits POR PÍXEL (un "token" en {0..255})
- Loss es CE pixel-a-pixel, no MSE
- Esto evita mode collapse: cada píxel tiene categorías discretas, el modelo no
  puede simplemente predecir "el promedio gris" porque CE penaliza no acertar
  el valor exacto

No usa CNN refiner (la salida ya es discreta, refinar no es trivial).
No usa vocab head (la imagen ES el medio, sin auxiliary CE de tokens).
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import TransformerWithBlanks
from ..data.render import CHAR_H, canvas_width_for_n


PIXEL_LEVELS = 256


class PixelSliceDecoder256(nn.Module):
    """Hidden state -> (256, H, W) logits sobre 256 niveles por píxel."""

    def __init__(self, hidden_size: int, slice_h: int, slice_w: int, base_channels: int = 64):
        super().__init__()
        self.slice_h = slice_h
        self.slice_w = slice_w
        self.base_channels = base_channels

        assert slice_h % 8 == 0 and slice_w % 8 == 0
        self.h_lo = slice_h // 8
        self.w_lo = slice_w // 8

        self.proj = nn.Linear(hidden_size, base_channels * self.h_lo * self.w_lo)

        c = base_channels
        self.up = nn.Sequential(
            nn.ConvTranspose2d(c, c // 2, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(c // 2, c // 4, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(c // 4, PIXEL_LEVELS, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        B, N, H = hidden.shape
        x = self.proj(hidden.reshape(B * N, H))
        x = x.reshape(B * N, self.base_channels, self.h_lo, self.w_lo)
        logits = self.up(x)
        logits = logits.reshape(B, N, PIXEL_LEVELS, self.slice_h, self.slice_w)
        return logits


class PixelHead256(nn.Module):
    """Aplica decoder a las N posiciones BLANK y concatena horizontalmente."""

    def __init__(self, hidden_size: int, n_blanks: int, base_channels: int = 64):
        super().__init__()
        self.n_blanks = n_blanks
        self.canvas_w = canvas_width_for_n(n_blanks)
        slice_w = self.canvas_w // n_blanks
        self.slice_w = slice_w
        self.slice_h = CHAR_H
        self.decoder = PixelSliceDecoder256(hidden_size, self.slice_h, slice_w, base_channels)

    def forward(self, blank_hiddens: torch.Tensor) -> torch.Tensor:
        slices = self.decoder(blank_hiddens)
        B, N, C, H, W = slices.shape
        logits = slices.permute(0, 2, 3, 1, 4).reshape(B, C, H, N * W)
        return logits


@dataclass
class VEILImageGPTOutput:
    pixel_logits: torch.Tensor
    draft_image: torch.Tensor
    blank_hiddens: torch.Tensor


class VEILImageGPTModel(nn.Module):
    """VEIL con pixel-level CE.

    Forward retorna logits (B, 256, H, W*N) y la imagen reconstruida via argmax
    para visualización.
    """

    def __init__(
        self,
        vocab_size: int,
        context_len: int,
        n_blanks: int,
        n_layers: int,
        hidden_size: int,
        n_heads: int,
        ffn_dim: int,
        pixel_head_channels: int = 64,
        dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.n_blanks = n_blanks

        self.transformer = TransformerWithBlanks(
            vocab_size=vocab_size,
            context_len=context_len,
            n_blanks=n_blanks,
            n_layers=n_layers,
            hidden_size=hidden_size,
            n_heads=n_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

        self.pixel_head = PixelHead256(
            hidden_size=hidden_size,
            n_blanks=n_blanks,
            base_channels=pixel_head_channels,
        )

    def forward(self, context_ids: torch.Tensor) -> VEILImageGPTOutput:
        blank_hiddens = self.transformer(context_ids)
        logits = self.pixel_head(blank_hiddens)
        with torch.no_grad():
            draft = logits.argmax(dim=1, keepdim=True).float() / (PIXEL_LEVELS - 1)
        return VEILImageGPTOutput(
            pixel_logits=logits,
            draft_image=draft,
            blank_hiddens=blank_hiddens,
        )

    def num_params(self) -> dict[str, int]:
        out = {}
        out['transformer'] = sum(p.numel() for p in self.transformer.parameters())
        out['pixel_head'] = sum(p.numel() for p in self.pixel_head.parameters())
        out['vocab_head'] = 0
        out['cnn'] = 0
        out['total'] = sum(out.values())
        return out
