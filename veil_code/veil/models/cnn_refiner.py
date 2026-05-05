"""CNN refiner con FiLM conditioning desde hidden states de los BLANK.

Recibe la imagen draft (B, 1, H, W*N) + los N hidden states de los BLANK.
Para cada bloque del CNN, los N hidden states se proyectan a (gamma, beta)
por slot. Cada slice horizontal del feature map recibe los gamma/beta de
su BLANK correspondiente.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLMResBlock(nn.Module):
    """Residual block con FiLM por slot."""

    def __init__(self, channels: int, hidden_size: int, n_blanks: int):
        super().__init__()
        self.channels = channels
        self.n_blanks = n_blanks
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, channels)
        self.gn2 = nn.GroupNorm(8, channels)
        self.film = nn.Linear(hidden_size, 2 * channels)

    def forward(self, x: torch.Tensor, blank_hiddens: torch.Tensor) -> torch.Tensor:
        B, C, H, W_total = x.shape
        N = self.n_blanks
        slot_w = W_total // N

        gb = self.film(blank_hiddens)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = gamma.transpose(1, 2).contiguous()
        beta = beta.transpose(1, 2).contiguous()
        gamma = gamma.repeat_interleave(slot_w, dim=2)
        beta = beta.repeat_interleave(slot_w, dim=2)
        gamma = gamma.unsqueeze(2)
        beta = beta.unsqueeze(2)

        h = self.conv1(x)
        h = self.gn1(h)
        h = h * (1 + gamma) + beta
        h = F.gelu(h)
        h = self.conv2(h)
        h = self.gn2(h)
        return F.gelu(x + h)


class CNNRefiner(nn.Module):
    """Stack de FiLMResBlocks. Mantiene resolución (1, H, W*N)."""

    def __init__(self, n_blocks: int, base_channels: int, hidden_size: int, n_blanks: int):
        super().__init__()
        self.n_blanks = n_blanks
        self.input_conv = nn.Conv2d(1, base_channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [FiLMResBlock(base_channels, hidden_size, n_blanks) for _ in range(n_blocks)]
        )
        self.output_conv = nn.Conv2d(base_channels, 1, kernel_size=3, padding=1)

    def forward(self, draft_image: torch.Tensor, blank_hiddens: torch.Tensor) -> torch.Tensor:
        x = self.input_conv(draft_image)
        x = F.gelu(x)
        for block in self.blocks:
            x = block(x, blank_hiddens)
        x = self.output_conv(x)
        return torch.sigmoid(x)
