"""Baselines del experimento 4.4.0:

- GPT estándar (1 token a la vez, vocab head)
- Parallel decoding puro (N posiciones BLANK, vocab head, sin imagen, sin CNN)

Parallel decoding puro NO recicla pesos de VEIL — se entrena desde cero con
solo vocab head para ser baseline limpia.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn

from .transformer import TransformerWithBlanks, StandardCausalTransformer
from .vocab_head import VocabHead


@dataclass
class BaselineOutput:
    vocab_logits: torch.Tensor


class GPTBaseline(nn.Module):
    """Transformer estándar prediciendo next token (config 1 del 4.4.0)."""

    def __init__(
        self,
        vocab_size: int,
        context_len: int,
        n_layers: int,
        hidden_size: int,
        n_heads: int,
        ffn_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.context_len = context_len
        self.transformer = StandardCausalTransformer(
            vocab_size=vocab_size,
            context_len=context_len,
            n_layers=n_layers,
            hidden_size=hidden_size,
            n_heads=n_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

    def forward(self, ids: torch.Tensor) -> BaselineOutput:
        logits = self.transformer(ids)
        return BaselineOutput(vocab_logits=logits)

    def num_params(self) -> dict[str, int]:
        n = sum(p.numel() for p in self.parameters())
        return {'total': n}


class ParallelDecodingBaseline(nn.Module):
    """Parallel decoding puro: N BLANK + vocab head, SIN pixel head, SIN CNN.

    Entrenamiento puro: vocab head es la única salida. Se entrena desde cero,
    NO se recicla del VEIL completo.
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
        dropout: float = 0.0,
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
        self.vocab_head = VocabHead(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            tied_embedding=self.transformer.tok_embed,
        )

    def forward(self, context_ids: torch.Tensor) -> BaselineOutput:
        blank_hiddens = self.transformer(context_ids)
        logits = self.vocab_head(blank_hiddens)
        return BaselineOutput(vocab_logits=logits)

    def num_params(self) -> dict[str, int]:
        n = sum(p.numel() for p in self.parameters())
        return {'total': n}


def build_model(cfg) -> nn.Module:
    """Factory según cfg.model.type. Lee de OmegaConf DictConfig."""
    from .veil import VEILModel

    mtype = cfg.model.type
    common = dict(
        vocab_size=cfg.model.vocab_size,
        context_len=cfg.model.context_len,
        n_layers=cfg.model.n_layers,
        hidden_size=cfg.model.hidden_size,
        n_heads=cfg.model.n_heads,
        ffn_dim=cfg.model.ffn_dim,
        dropout=cfg.model.get('dropout', 0.0),
    )

    if mtype == 'gpt':
        return GPTBaseline(**common)
    if mtype == 'parallel':
        return ParallelDecodingBaseline(n_blanks=cfg.model.n_blanks, **common)
    if mtype == 'veil':
        return VEILModel(
            n_blanks=cfg.model.n_blanks,
            cnn_blocks=cfg.model.cnn_blocks,
            cnn_channels=cfg.model.cnn_channels,
            pixel_head_channels=cfg.model.get('pixel_head_channels', 64),
            use_cnn=cfg.model.use_cnn,
            use_vocab_head=cfg.model.get('use_vocab_head', True),
            **common,
        )
    if mtype == 'veil_imagegpt':
        from .veil_imagegpt import VEILImageGPTModel
        return VEILImageGPTModel(
            n_blanks=cfg.model.n_blanks,
            pixel_head_channels=cfg.model.get('pixel_head_channels', 64),
            **common,
        )
    raise ValueError(f'Unknown model type: {mtype}')
