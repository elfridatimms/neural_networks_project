"""Predviđanje na cijeloj slici kliznim prozorom s preklapanjem."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from device import autocast


def _positions(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    pos = list(range(0, length - patch, stride))
    pos.append(length - patch)  # zadnji prozor poravnat s rubom slike
    return pos


@torch.no_grad()
def predict_full_image(model, image: torch.Tensor, patch: int, stride: int,
                       batch_size: int = 4, amp: bool = False) -> torch.Tensor:
    """image: CxHxW (na uređaju modela). Vraća HxW vjerojatnosti (prosjek preklopljenih prozora)."""
    model.eval()
    _, h, w = image.shape
    ph, pw = max(patch - h, 0), max(patch - w, 0)
    if ph or pw:
        image = F.pad(image, (0, pw, 0, ph))
    H, W = image.shape[1:]
    coords = [(y, x) for y in _positions(H, patch, stride) for x in _positions(W, patch, stride)]
    prob = torch.zeros((H, W), device=image.device)
    count = torch.zeros((H, W), device=image.device)
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = torch.stack([image[:, y:y + patch, x:x + patch] for y, x in chunk])
        with autocast(image.device, amp):
            out = torch.sigmoid(model(batch).float())[:, 0]
        for (y, x), p in zip(chunk, out):
            prob[y:y + patch, x:x + patch] += p
            count[y:y + patch, x:x + patch] += 1
    return (prob / count)[:h, :w]
