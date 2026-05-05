"""Perceptual loss usando features de VGG16 pre-entrenado en ImageNet.

Para texto a baja resolución (32x80 px en char N=5), solo usamos las primeras
2-3 capas convolucionales — capturan bordes y formas locales sin necesidad
de feature maps grandes. Layers más profundas no aportan a esta resolución.

VGG16 pre-trained pesa ~528MB pero solo cargamos el classifier vacío y los
primeros bloques.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class VGGPerceptual(nn.Module):
    """Extrae features de las primeras conv layers de VGG16."""

    def __init__(self, layer_indices: tuple[int, ...] = (3, 8, 15)):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        self.layer_indices = layer_indices
        max_idx = max(layer_indices)
        self.features = vgg[: max_idx + 1]
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
        self.register_buffer('mean', torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        feats = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.layer_indices:
                feats.append(x)
        return feats


def perceptual_loss(pred: torch.Tensor, target: torch.Tensor, vgg: VGGPerceptual) -> torch.Tensor:
    """MSE entre features VGG de pred vs target."""
    fp = vgg(pred)
    with torch.no_grad():
        ft = vgg(target)
    loss = sum(F.mse_loss(p, t) for p, t in zip(fp, ft))
    return loss / len(fp)
