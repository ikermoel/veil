"""Vocab head: hidden state -> logits sobre vocabulario para cada posición BLANK.

Existe SOLO durante training como ancla semántica (rueditas de bici). En
inference se descarta.
"""
import torch
import torch.nn as nn


class VocabHead(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, tied_embedding: nn.Embedding | None = None):
        super().__init__()
        self.proj = nn.Linear(hidden_size, vocab_size, bias=False)
        if tied_embedding is not None:
            self.proj.weight = tied_embedding.weight

    def forward(self, blank_hiddens: torch.Tensor) -> torch.Tensor:
        return self.proj(blank_hiddens)
