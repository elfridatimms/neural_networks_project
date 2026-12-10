"""Vidno polje (FOV), skaliranje na zajednički promjer FOV-a i varijante predobrade."""
from __future__ import annotations

import cv2
import numpy as np

N_CHANNELS = {"rgb": 3, "green": 1, "clahe": 1, "clahe_gamma": 1}


def read_image(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: str) -> np.ndarray:
    """Binarna maska (0/1). Kod RGB(A) maski čita se prvi kanal."""
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 127).astype(np.uint8)


def fov_mask(rgb: np.ndarray, threshold: int = 4) -> np.ndarray:
    """Vidno polje, ista definicija kao data_analysis.fov_mask (ovdje u OpenCV-u radi brzine):
    prag na najsvjetlijem kanalu, otvaranje diskom polumjera 3, najveća komponenta, popunjene rupe."""
    binary = (rgb.max(axis=2) > threshold).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.ones(binary.shape, np.uint8)
    out = np.zeros_like(binary)
    cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
    return out


def fov_diameter(fov: np.ndarray) -> float:
    """Promjer kruga iste površine kao FOV (kao fov_diam_px u analizi podataka)."""
    return float(2 * np.sqrt(max(int(fov.sum()), 1) / np.pi))


def rescale_to_fov(rgb, mask, fov, target_diameter: int, tolerance: float):
    """Skalira sliku tako da FOV ima zadani promjer (CHASE_DB1 -> rezolucija FIVES-a)."""
    scale = target_diameter / fov_diameter(fov)
    if abs(scale - 1.0) <= tolerance:
        return rgb, mask, fov
    h, w = rgb.shape[:2]
    size = (int(round(w * scale)), int(round(h * scale)))
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    rgb = cv2.resize(rgb, size, interpolation=interp)
    # maska se skalira linearno pa binarizira: glađi rubovi nego kod najbližeg susjeda
    mask = (cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
    fov = cv2.resize(fov, size, interpolation=cv2.INTER_NEAREST)
    return rgb, mask, fov


def apply_preprocessing(rgb: np.ndarray, variant: str, clip_limit: float = 0.01,
                        kernel_size: int = 64, gamma: float = 1.2) -> np.ndarray:
    """Vraća float32 sliku HxWxC u rasponu [0, 1]. Primjenjuje se na cijelu sliku.

    CLAHE približno odgovara skimage.exposure.equalize_adapthist(g, clip_limit, kernel_size) iz analize
    podataka: OpenCV-ov clipLimit izražen je u odnosu na jednoliki histogram (256 razreda),
    pa je clipLimit = clip_limit * 256, a broj prozora = veličina slike / kernel_size. Implementacije
    nisu identične piksel po piksel; OpenCV je izabran jer je na slikama 2048 x 2048 višestruko brži.
    """
    if variant == "rgb":
        out = rgb
    elif variant in ("green", "clahe", "clahe_gamma"):
        g = rgb[..., 1]
        if variant != "green":
            h, w = g.shape
            grid = (max(round(w / kernel_size), 1), max(round(h / kernel_size), 1))
            clahe = cv2.createCLAHE(clipLimit=clip_limit * 256, tileGridSize=grid)
            g = clahe.apply(g)
        out = g[..., None]
    else:
        raise ValueError(f"Nepoznata predobrada: {variant}")
    out = out.astype(np.float32) / 255.0
    if variant == "clahe_gamma":
        out = np.power(out, gamma)
    return out


def load_sample(image_path: str, mask_path: str, data_cfg: dict):
    """Slika (float32 HxWxC), maska (uint8 HxW) i FOV (uint8 HxW) nakon skaliranja i predobrade."""
    rgb = read_image(image_path)
    mask = read_mask(mask_path)
    fov = fov_mask(rgb)
    rgb, mask, fov = rescale_to_fov(rgb, mask, fov, data_cfg["target_fov_diameter"],
                                    data_cfg["rescale_tolerance"])
    img = apply_preprocessing(rgb, data_cfg["preprocessing"], data_cfg["clahe_clip_limit"],
                              data_cfg["clahe_kernel_size"], data_cfg["gamma"])
    return img, mask, fov
