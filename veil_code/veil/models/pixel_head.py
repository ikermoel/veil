"""Pixel head: hidden state -> slice de imagen (1, H, W) por posición BLANK.

Cada slice se concatena horizontalmente con los demás para formar la imagen
completa del bloque (1, H, W*N). H=32 (CHAR_H), W=24 por slot (480/20).

Implementación: linear projection + transposed convs upsampleando desde un
feature map espacial pequeño. El factor exacto se calcula para que (H, W)
caiga exacto.
"""
import torch
import torch.nn as nn

from ..data.render import CHAR_H, canvas_width_for_n


class PixelSliceDecoder(nn.Module):
    """Decodifica un hidden state a un slice de imagen (1, H, W).

    Estrategia simple: linear -> reshape a (C, H/8, W/8) -> tres transposed
    convs stride 2 -> (1, H, W). H=32, W = canvas_w / N.
    """

    def __init__(self, hidden_size: int, slice_h: int, slice_w: int, base_channels: int = 64):
        super().__init__()
        self.slice_h = slice_h
        self.slice_w = slice_w
        self.base_channels = base_channels

        assert slice_h % 8 == 0, f'slice_h={slice_h} debe ser múltiplo de 8'
        assert slice_w % 8 == 0, f'slice_w={slice_w} debe ser múltiplo de 8'
        self.h_lo = slice_h // 8
        self.w_lo = slice_w // 8

        self.proj = nn.Linear(hidden_size, base_channels * self.h_lo * self.w_lo)

        c = base_channels
        self.up = nn.Sequential(
            nn.ConvTranspose2d(c, c // 2, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(c // 2, c // 4, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(c // 4, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        B, N, H = hidden.shape
        x = self.proj(hidden.reshape(B * N, H))
        x = x.reshape(B * N, self.base_channels, self.h_lo, self.w_lo)
        img = self.up(x)
        img = img.reshape(B, N, 1, self.slice_h, self.slice_w)
        return img


class PixelHead(nn.Module):
    """Aplica PixelSliceDecoder a las N posiciones BLANK y concatena horizontalmente.

    Output: imagen del bloque (B, 1, H, W*N) donde cada slot horizontal viene
    del hidden state correspondiente.
    """

    def __init__(self, hidden_size: int, n_blanks: int, base_channels: int = 64):
        super().__init__()
        self.n_blanks = n_blanks
        self.canvas_w = canvas_width_for_n(n_blanks)
        slice_w = self.canvas_w // n_blanks
        assert slice_w * n_blanks == self.canvas_w, (
            f'canvas_w {self.canvas_w} no divisible por n_blanks {n_blanks}'
        )
        self.slice_w = slice_w
        self.slice_h = CHAR_H

        self.decoder = PixelSliceDecoder(hidden_size, self.slice_h, slice_w, base_channels)

    def forward(self, blank_hiddens: torch.Tensor) -> torch.Tensor:
        slices = self.decoder(blank_hiddens)
        B, N, C, H, W = slices.shape
        img = slices.permute(0, 2, 3, 1, 4).reshape(B, C, H, N * W)
        return img
