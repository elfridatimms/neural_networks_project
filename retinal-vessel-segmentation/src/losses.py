"""Funkcija gubitka: kombinacija binarne unakrsne entropije i Dice gubitka."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """L = w_bce * BCE + w_dice * (1 - Dice).

    Dice se računa na vjerojatnostima (meki Dice) po slici pa uprosječuje, što ga čini
    manje osjetljivim na neuravnoteženost klasa od BCE-a (Milletari i sur., 2016).
    """

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, eps: float = 1.0):
        super().__init__()
        self.bce_weight, self.dice_weight, self.eps = bce_weight, dice_weight, eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = logits.new_zeros(())
        if self.bce_weight > 0:
            loss = loss + self.bce_weight * F.binary_cross_entropy_with_logits(logits, target)
        if self.dice_weight > 0:
            p = torch.sigmoid(logits.float())
            inter = (p * target).sum(dim=(1, 2, 3))
            denom = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
            dice = (2 * inter + self.eps) / (denom + self.eps)
            loss = loss + self.dice_weight * (1 - dice.mean())
        return loss
