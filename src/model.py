"""
Siamese network: a shared single-channel ResNet-18 embeds two cleaned scans,
and contrastive loss pulls same-gun pairs together and pushes different-gun
pairs apart by at least a margin.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_embedder(embed_dim: int = 128, pretrained: bool = True) -> nn.Module:
    # in_chans=1: these are single-channel height/texture maps, not RGB photos
    return timm.create_model("resnet18", pretrained=pretrained, in_chans=1, num_classes=embed_dim)


def pair_distance(net: nn.Module, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.pairwise_distance(F.normalize(net(a)), F.normalize(net(b)))


def contrastive_loss(net: nn.Module, a: torch.Tensor, b: torch.Tensor,
                      same: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """same: 1.0 for same-gun pairs, 0.0 for different-gun pairs."""
    d = pair_distance(net, a, b)
    return (same * d ** 2 + (1 - same) * F.relu(margin - d) ** 2).mean()
