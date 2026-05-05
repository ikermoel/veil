"""OCR diferenciable para char-level. CNN que clasifica chars en cada slot.

Pre-entrenado en (rendered_image → char_ids). Después se usa congelado en
VEIL training para producir gradiente diferenciable hacia "imagen legible".
"""
import torch
import torch.nn as nn
from ..data.char_render import CHAR_VOCAB, CHAR_W, CHAR_H


class CharOCR(nn.Module):
    """Por cada slot de CHAR_W=16 px, predice char_id (128 clases).

    Input:  (B, 1, CHAR_H, n_blanks * CHAR_W)
    Output: (B, n_blanks, CHAR_VOCAB) logits.
    """

    def __init__(self, n_blanks: int):
        super().__init__()
        self.n_blanks = n_blanks
        self.slot_w = CHAR_W
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),  # 16x8
            nn.Conv2d(32, 64, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),  # 8x4
            nn.Conv2d(64, 128, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),  # 1x1
        )
        self.head = nn.Linear(128, CHAR_VOCAB)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        slots = x.unfold(3, self.slot_w, self.slot_w)
        slots = slots.permute(0, 3, 1, 2, 4).contiguous().reshape(B * self.n_blanks, 1, CHAR_H, self.slot_w)
        feat = self.conv(slots).reshape(B * self.n_blanks, 128)
        return self.head(feat).reshape(B, self.n_blanks, CHAR_VOCAB)
