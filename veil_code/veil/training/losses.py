"""Losses para VEIL y baselines.

VEIL: loss_total = alpha * MSE(draft, target_img) + beta * CE(vocab_logits, target_ids)
                 + MSE(refined, target_img)  [si use_cnn]

Baselines: solo CE.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossOutput:
    total: torch.Tensor
    pixel_draft: torch.Tensor | None = None
    pixel_refined: torch.Tensor | None = None
    vocab_ce: torch.Tensor | None = None


def _weighted_mse(pred: torch.Tensor, target: torch.Tensor, text_weight: float) -> torch.Tensor:
    """MSE con pesos por píxel: pixels oscuros (texto) cuentan text_weight veces más."""
    if text_weight == 1.0:
        return F.mse_loss(pred, target)
    weights = 1.0 + (text_weight - 1.0) * (1.0 - target)
    sq_err = (pred - target) ** 2
    return (weights * sq_err).mean()


def veil_loss(
    output,
    target_image: torch.Tensor,
    target_ids: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    text_weight: float = 1.0,
) -> LossOutput:
    """Calcula loss completa de VEIL.

    Args:
      output: VEILOutput
      target_image: (B, 1, H, W*N) imagen ground truth
      target_ids: (B, N) tokens del bloque target
      text_weight: peso de pixels no-blancos en MSE. >1 fuerza al modelo a
                   priorizar pixels de texto sobre fondo blanco.
    """
    pixel_draft_loss = _weighted_mse(output.draft_image, target_image, text_weight)
    total = alpha * pixel_draft_loss

    vocab_ce = None
    if output.vocab_logits is not None:
        B, N, V = output.vocab_logits.shape
        vocab_ce = F.cross_entropy(
            output.vocab_logits.reshape(B * N, V),
            target_ids.reshape(B * N),
        )
        total = total + beta * vocab_ce

    pixel_refined_loss = None
    if output.refined_image is not None:
        pixel_refined_loss = _weighted_mse(output.refined_image, target_image, text_weight)
        total = total + pixel_refined_loss

    return LossOutput(
        total=total,
        pixel_draft=pixel_draft_loss.detach(),
        pixel_refined=pixel_refined_loss.detach() if pixel_refined_loss is not None else None,
        vocab_ce=vocab_ce.detach() if vocab_ce is not None else None,
    )


def parallel_loss(output, target_ids: torch.Tensor) -> LossOutput:
    """CE sobre las N posiciones BLANK."""
    B, N, V = output.vocab_logits.shape
    ce = F.cross_entropy(
        output.vocab_logits.reshape(B * N, V),
        target_ids.reshape(B * N),
    )
    return LossOutput(total=ce, vocab_ce=ce.detach())


def imagegpt_loss(output, target_image: torch.Tensor) -> LossOutput:
    """Pixel-level CE para VEIL Image-GPT.

    target_image: (B, 1, H, W*N) en [0,1]. Se cuantiza a {0..255} y se computa
    CE pixel-a-pixel contra los 256 logits de output.pixel_logits.
    """
    target_quantized = (target_image.squeeze(1) * 255.0).clamp(0, 255).long()
    logits = output.pixel_logits
    loss = F.cross_entropy(logits, target_quantized)
    return LossOutput(total=loss, pixel_draft=loss.detach())


def gpt_loss(output, target_ids: torch.Tensor) -> LossOutput:
    """CE de next-token prediction estándar.

    target_ids: (B, T) — el modelo predice ids[:, 1:] dado ids[:, :-1].
    En la práctica el batch ya contiene los ids alineados.
    """
    logits = output.vocab_logits[:, :-1, :]
    targets = target_ids[:, 1:]
    B, T, V = logits.shape
    ce = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
    return LossOutput(total=ce, vocab_ce=ce.detach())
