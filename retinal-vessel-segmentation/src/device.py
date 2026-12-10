"""Izbor uređaja: NVIDIA GPU (cuda), Appleov GPU (mps) ili procesor."""
from __future__ import annotations

import os

# operacije koje MPS ne podržava izvode se na procesoru umjesto da prekinu treniranje
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402


def get_device(name: str | None = None) -> torch.device:
    """name: null/auto = najbolji dostupni; inače "cuda", "mps" ili "cpu"."""
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device, enabled: bool):
    """Mješovita preciznost koristi se samo na NVIDIA GPU-u."""
    return torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                          enabled=enabled and device.type == "cuda")
