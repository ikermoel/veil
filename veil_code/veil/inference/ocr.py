"""Wrapper sobre PaddleOCR. Lazy-loaded para no penalizar imports."""
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=1)
def _get_paddle():
    from paddleocr import PaddleOCR
    return PaddleOCR(use_angle_cls=False, lang='en', show_log=False)


def image_tensor_to_uint8(img: torch.Tensor) -> np.ndarray:
    """Convierte tensor (1, H, W) o (H, W) en [0,1] a uint8 ndarray (H, W, 3)."""
    if img.dim() == 3:
        img = img.squeeze(0)
    arr = (img.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    return np.stack([arr, arr, arr], axis=-1)


def ocr_decode(img: torch.Tensor) -> str:
    """Decodifica una imagen (1, H, W) o (H, W) a texto."""
    ocr = _get_paddle()
    arr = image_tensor_to_uint8(img)
    result = ocr.ocr(arr, cls=False)
    if not result or not result[0]:
        return ''
    parts = [line[1][0] for line in result[0] if line and line[1]]
    return ' '.join(parts)


def ocr_decode_batch(imgs: torch.Tensor) -> list[str]:
    """Decodifica un batch (B, 1, H, W). PaddleOCR no batches por defecto, iteramos."""
    return [ocr_decode(imgs[i]) for i in range(imgs.shape[0])]
