"""Pipeline de renderizado texto -> imagen.

Canvas de ancho fijo. Sin alineación 1:1 token-carácter. El modelo aprende
a paddear con espacios al final cuando los tokens BPE no llenan el canvas.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


CHAR_W = 16
CHAR_H = 32
DEFAULT_FONT_NAME = 'DejaVuSansMono.ttf'


def canvas_width_for_n(n: int) -> int:
    """Capacidad horizontal en píxeles para un bloque de N tokens BPE.

    Heurística: chars/token variable según N para evitar truncación excesiva
    en bloques chicos (un token BPE puede tener 1-5 chars), con margen al
    promedio (~1.3 chars/token).

    Redondeo: canvas_w siempre múltiplo de n*8 (requerido por pixel head:
    slot_w = canvas_w/n debe ser divisible por 8 para tres transposed convs).
    """
    import math
    if n == 1:
        chars_per_token = 4.0
    elif n <= 4:
        chars_per_token = 2.0
    else:
        chars_per_token = 1.5
    target_w = n * chars_per_token * CHAR_W
    granularity = n * 8
    canvas_w = max(granularity, math.ceil(target_w / granularity) * granularity)
    return canvas_w


@lru_cache(maxsize=4)
def _load_font(size: int = CHAR_H) -> ImageFont.FreeTypeFont:
    """Carga DejaVu Sans Mono. Busca en system paths comunes."""
    candidates = [
        f'/usr/share/fonts/truetype/dejavu/{DEFAULT_FONT_NAME}',
        f'/Library/Fonts/{DEFAULT_FONT_NAME}',
        f'/System/Library/Fonts/{DEFAULT_FONT_NAME}',
        f'/usr/share/fonts/TTF/{DEFAULT_FONT_NAME}',
        DEFAULT_FONT_NAME,
    ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except (OSError, IOError):
            continue
    raise FileNotFoundError(
        f'No se encontró {DEFAULT_FONT_NAME}. Instala con:\n'
        '  apt install fonts-dejavu  (Linux)\n'
        '  o coloca DejaVuSansMono.ttf en el cwd'
    )


def render_text_to_array(text: str, n_tokens: int, invert: bool = False) -> np.ndarray:
    """Renderiza `text` en un canvas (CHAR_H, canvas_width_for_n(n_tokens)).

    Args:
      invert: si True, texto BLANCO sobre fondo NEGRO (invierte clase mayoritaria).

    Retorna ndarray uint8 shape (H, W).
    """
    width = canvas_width_for_n(n_tokens)
    height = CHAR_H

    max_chars = width // CHAR_W
    text = text.replace('\n', ' ').replace('\t', ' ')
    if len(text) > max_chars:
        text = text[:max_chars]

    bg, fg = (0, 255) if invert else (255, 0)
    img = Image.new('L', (width, height), color=bg)
    draw = ImageDraw.Draw(img)
    font = _load_font(CHAR_H)
    draw.text((0, 0), text, fill=fg, font=font)

    return np.asarray(img, dtype=np.uint8)


def render_block(token_ids: list[int], n_tokens: int, decode_fn) -> torch.Tensor:
    """Renderiza un bloque de tokens BPE a tensor (1, H, W) en [0, 1]."""
    text = decode_fn(token_ids)
    arr = render_text_to_array(text, n_tokens)
    tensor = torch.from_numpy(arr).float() / 255.0
    return tensor.unsqueeze(0)


def render_batch(blocks_token_ids: list[list[int]], n_tokens: int, decode_fn) -> torch.Tensor:
    """Renderiza B bloques. Retorna (B, 1, H, W*1) — un canvas por bloque."""
    tensors = [render_block(ids, n_tokens, decode_fn) for ids in blocks_token_ids]
    return torch.stack(tensors, dim=0)
