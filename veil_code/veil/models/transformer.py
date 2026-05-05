"""Transformer causal estilo nanoGPT con N posiciones BLANK appendadas."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert hidden_size % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class FFN(nn.Module):
    def __init__(self, hidden_size: int, ffn_dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, ffn_dim: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = CausalSelfAttention(hidden_size, n_heads, dropout)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.ffn = FFN(hidden_size, ffn_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerWithBlanks(nn.Module):
    """Transformer causal con N posiciones BLANK appendeadas al final del contexto.

    Cada BLANK_i tiene su propio embedding aprendido (no representa una palabra
    sino "soy el slot i del bloque a generar"). Las N posiciones blank atienden
    causalmente al contexto y entre sí (BLANK_i ve BLANK_0..BLANK_{i-1}).

    Output: hidden states de las N posiciones blank, shape (B, N, hidden_size).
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
        self.vocab_size = vocab_size
        self.context_len = context_len
        self.n_blanks = n_blanks
        self.hidden_size = hidden_size

        max_seq = context_len + n_blanks
        self.tok_embed = nn.Embedding(vocab_size, hidden_size)
        self.pos_embed = nn.Embedding(max_seq, hidden_size)
        self.blank_embed = nn.Embedding(n_blanks, hidden_size)

        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(hidden_size, n_heads, ffn_dim, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(hidden_size)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, context_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
          context_ids: (B, context_len) tokens del contexto

        Returns:
          blank_hiddens: (B, n_blanks, hidden_size) hidden states de las posiciones BLANK
        """
        B, T = context_ids.shape
        N = self.n_blanks
        device = context_ids.device

        ctx_tok = self.tok_embed(context_ids)
        blank_tok = self.blank_embed(torch.arange(N, device=device)).unsqueeze(0).expand(B, -1, -1)
        x = torch.cat([ctx_tok, blank_tok], dim=1)

        positions = torch.arange(T + N, device=device)
        x = x + self.pos_embed(positions).unsqueeze(0)
        x = self.drop(x)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        blank_hiddens = x[:, T:, :]
        return blank_hiddens


class StandardCausalTransformer(nn.Module):
    """Transformer estilo GPT estándar (sin blanks, predice next token)."""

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
        self.vocab_size = vocab_size
        self.context_len = context_len
        self.hidden_size = hidden_size

        self.tok_embed = nn.Embedding(vocab_size, hidden_size)
        self.pos_embed = nn.Embedding(context_len, hidden_size)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(hidden_size, n_heads, ffn_dim, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.head.weight = self.tok_embed.weight

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        device = ids.device
        x = self.tok_embed(ids) + self.pos_embed(torch.arange(T, device=device)).unsqueeze(0)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)
