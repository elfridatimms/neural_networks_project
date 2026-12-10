"""Modeli: osnovni U-Net (Ronneberger i sur., 2015) i U-Net s predtreniranim koderom."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from preprocessing import N_CHANNELS


class ConvBlock(nn.Sequential):
    """Dva puta (konvolucija 3x3 -> BatchNorm -> ReLU)."""

    def __init__(self, c_in: int, c_out: int, dropout: float = 0.0):
        layers = [
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        super().__init__(*layers)


class UNet(nn.Module):
    """Koder-dekoder s preskočnim vezama. Izlaz su logiti iste veličine kao ulaz.

    Za razliku od izvornog rada koristi dopunu (padding) pa se veličina ne smanjuje,
    te BatchNorm radi stabilnijeg treniranja.
    """

    def __init__(self, in_channels: int, base_channels: int = 32, depth: int = 4, dropout: float = 0.0):
        super().__init__()
        chans = [base_channels * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList()
        c = in_channels
        for ch in chans[:-1]:
            self.down.append(ConvBlock(c, ch))
            c = ch
        self.bottleneck = ConvBlock(c, chans[-1], dropout)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        c = chans[-1]
        for ch in reversed(chans[:-1]):
            self.up.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            self.dec.append(ConvBlock(2 * ch, ch))
            c = ch
        self.head = nn.Conv2d(c, 1, 1)
        self.divisor = 2**depth

    def forward(self, x):
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def build_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    in_ch = N_CHANNELS[cfg["data"]["preprocessing"]]
    if m["arch"] == "unet":
        return UNet(in_ch, m["base_channels"], m["depth"], m["dropout"])
    if m["arch"] == "smp_unet":
        import segmentation_models_pytorch as smp
        # Za in_channels != 3 biblioteka sama prilagođava težine prvog sloja.
        return smp.Unet(m["encoder"], encoder_weights=m["encoder_weights"], in_channels=in_ch, classes=1)
    raise ValueError(f"Nepoznata arhitektura: {m['arch']}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
