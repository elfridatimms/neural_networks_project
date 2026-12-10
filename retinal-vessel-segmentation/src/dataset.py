"""Skupovi podataka: nasumični izresci za treniranje i cijele slike za validaciju/testiranje."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocessing import load_sample


def read_split(cfg: dict, split: str) -> pd.DataFrame:
    """Redci iz splits/split.csv za zadani podskup (train | val | test)."""
    df = pd.read_csv(cfg["data"]["split_csv"])
    df = df[df["split"] == split].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"Podskup '{split}' je prazan ({cfg['data']['split_csv']}).")
    return df


def _paths(row, cfg):
    root = Path(cfg["data"]["root"])
    return str(root / row["image"]), str(root / row["mask"])


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


class PatchDataset(Dataset):
    """Nasumični izresci patch_size x patch_size s augmentacijom."""

    def __init__(self, cfg: dict, split: str = "train"):
        self.cfg = cfg
        self.df = read_split(cfg, split)
        self.patch = cfg["data"]["patch_size"]
        self.k = cfg["data"]["crops_per_image"]
        self.aug = cfg["augmentation"]

    def __len__(self):
        return len(self.df) * self.k

    def __getitem__(self, i):
        row = self.df.iloc[i // self.k]
        img, mask, _ = load_sample(*_paths(row, self.cfg), self.cfg["data"])
        rng = np.random.default_rng(torch.randint(0, 2**31 - 1, (1,)).item())
        img, mask = self._crop(img, mask, rng)
        img, mask = self._augment(img, mask, rng)
        return _to_tensor(img), torch.from_numpy(np.ascontiguousarray(mask[None])).float()

    def _crop(self, img, mask, rng):
        p = self.patch
        h, w = mask.shape
        if h < p or w < p:  # dopuna nulama ako je slika manja od izreska
            ph, pw = max(p - h, 0), max(p - w, 0)
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)))
            mask = np.pad(mask, ((0, ph), (0, pw)))
            h, w = mask.shape
        y = int(rng.integers(0, h - p + 1))
        x = int(rng.integers(0, w - p + 1))
        return img[y:y + p, x:x + p], mask[y:y + p, x:x + p]

    def _augment(self, img, mask, rng):
        a = self.aug
        if a["hflip"] and rng.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if a["vflip"] and rng.random() < 0.5:
            img, mask = img[::-1], mask[::-1]
        if a["rot90"]:
            k = int(rng.integers(0, 4))
            img, mask = np.rot90(img, k), np.rot90(mask, k)
        if a["contrast"] > 0:
            c = 1.0 + rng.uniform(-a["contrast"], a["contrast"])
            img = (img - img.mean()) * c + img.mean()
        if a["brightness"] > 0:
            img = img + rng.uniform(-a["brightness"], a["brightness"])
        return np.clip(img, 0.0, 1.0).astype(np.float32), mask


class FullImageDataset(Dataset):
    """Cijele slike za klizni prozor. Vraća (slika, maska, FOV, indeks retka)."""

    def __init__(self, cfg: dict, split: str, max_images: int | None = None):
        self.cfg = cfg
        self.df = read_split(cfg, split)
        if max_images and max_images < len(self.df):
            # ravnomjerno raspoređen poduzorak: split.csv je poredan po izvoru i bolesti,
            # pa bi prvih N slika bilo iz samo jedne kategorije
            idx = np.linspace(0, len(self.df) - 1, max_images).round().astype(int)
            self.df = self.df.iloc[idx].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img, mask, fov = load_sample(*_paths(self.df.iloc[i], self.cfg), self.cfg["data"])
        return _to_tensor(img), torch.from_numpy(mask), torch.from_numpy(fov), i
