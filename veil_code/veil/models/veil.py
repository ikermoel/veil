"""Modelo VEIL completo: transformer con N BLANK + dual head + CNN refiner.

Forward retorna todo lo que las losses necesitan.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn

from .transformer import TransformerWithBlanks
from .pixel_head import PixelHead
from .vocab_head import VocabHead
from .cnn_refiner import CNNRefiner


@dataclass
class VEILOutput:
    draft_image: torch.Tensor
    refined_image: torch.Tensor | None
    vocab_logits: torch.Tensor | None
    blank_hiddens: torch.Tensor


class VEILModel(nn.Module):
    """Modelo VEIL completo, configurable.

    Flags:
      use_cnn: si False, no se aplica CNN refiner (config sin CNN del 4.4.0)
      use_vocab_head: si False, solo pixel head (ablation 4.4.3)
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
        cnn_blocks: int,
        cnn_channels: int,
        pixel_head_channels: int = 64,
        use_cnn: bool = True,
        use_vocab_head: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.use_cnn = use_cnn
        self.use_vocab_head = use_vocab_head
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

        self.pixel_head = PixelHead(
            hidden_size=hidden_size,
            n_blanks=n_blanks,
            base_channels=pixel_head_channels,
        )

        if use_vocab_head:
            self.vocab_head = VocabHead(
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                tied_embedding=self.transformer.tok_embed,
            )
        else:
            self.vocab_head = None

        if use_cnn:
            self.cnn = CNNRefiner(
                n_blocks=cnn_blocks,
                base_channels=cnn_channels,
                hidden_size=hidden_size,
                n_blanks=n_blanks,
            )
        else:
            self.cnn = None

    def forward(self, context_ids: torch.Tensor) -> VEILOutput:
        blank_hiddens = self.transformer(context_ids)
        draft = self.pixel_head(blank_hiddens)
        refined = self.cnn(draft, blank_hiddens) if self.cnn is not None else None
        vocab_logits = self.vocab_head(blank_hiddens) if self.vocab_head is not None else None
        return VEILOutput(
            draft_image=draft,
            refined_image=refined,
            vocab_logits=vocab_logits,
            blank_hiddens=blank_hiddens,
        )

    def num_params(self) -> dict[str, int]:
        out = {}
        out['transformer'] = sum(p.numel() for p in self.transformer.parameters())
        out['pixel_head'] = sum(p.numel() for p in self.pixel_head.parameters())
        out['vocab_head'] = sum(p.numel() for p in self.vocab_head.parameters()) if self.vocab_head else 0
        out['cnn'] = sum(p.numel() for p in self.cnn.parameters()) if self.cnn else 0
        out['total'] = sum(out.values())
        return out
