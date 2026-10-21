"""Perdida de Q1: L = L_clas + lambda * L_seg, con L_seg enmascarada por disponibilidad de supervision."""

from __future__ import annotations

import torch
import torch.nn.functional as F

LAMBDA = 1.0


def seg_loss_per_sample(seg_logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE + Dice por muestra, forma (B,)."""
    bce = F.binary_cross_entropy_with_logits(seg_logit, target, reduction="none").mean((1, 2, 3))
    p = torch.sigmoid(seg_logit)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + dice


def q1_loss(logit, seg_logit, label, mask, has_mask, lam: float = LAMBDA):
    """Devuelve (total, clasificacion, segmentacion). La segmentacion es la media sobre las muestras
    con mascara disponible; si el lote no trae ninguna, vale 0 y no aporta gradiente."""
    l_cls = F.binary_cross_entropy_with_logits(logit, label)
    if has_mask.any():
        l_seg = seg_loss_per_sample(seg_logit, mask)[has_mask].mean()
    else:
        l_seg = logit.new_zeros(())
    return l_cls + lam * l_seg, l_cls, l_seg
