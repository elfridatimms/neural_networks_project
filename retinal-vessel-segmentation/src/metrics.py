"""Metrike po slici, računate samo unutar vidnog polja (FOV)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

EPS = 1e-9


def confusion(pred: np.ndarray, target: np.ndarray, region: np.ndarray):
    r = region.astype(bool)
    p, t = pred.astype(bool)[r], target.astype(bool)[r]
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    tn = int(p.size - tp - fp - fn)
    return tp, fp, fn, tn


def basic_metrics(pred, target, region) -> dict:
    tp, fp, fn, tn = confusion(pred, target, region)
    return {
        "dice": 2 * tp / (2 * tp + fp + fn + EPS),
        "precision": tp / (tp + fp + EPS),
        "recall": tp / (tp + fn + EPS),
        "specificity": tn / (tn + fp + EPS),
    }


def pr_auc(prob: np.ndarray, target: np.ndarray, region: np.ndarray, bins: int = 1000) -> float:
    """Prosječna preciznost (površina ispod PR krivulje) iz histograma vjerojatnosti.

    Histogram umjesto sortiranja svih piksela: slike imaju oko 4 milijuna piksela.
    """
    r = region.astype(bool)
    p, t = prob[r], target.astype(bool)[r]
    idx = np.minimum((p * bins).astype(np.int64), bins - 1)
    pos = np.bincount(idx[t], minlength=bins)[::-1].astype(np.float64)   # od najvišeg praga
    neg = np.bincount(idx[~t], minlength=bins)[::-1].astype(np.float64)
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    if tp[-1] == 0:
        return float("nan")
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def thin_vessel_masks(target: np.ndarray, fov_diameter: int, width_permille: float, dilation: int):
    """Dijeli referentnu masku na tanke i debele žile.

    Širina u točki skeleta = dvostruka udaljenost do ruba maske. Svaki piksel žile
    pridružuje se najbližoj točki skeleta; tanak je ako je ta točka uža od praga.
    Vraća (maska tankih žila, područje vrednovanja): područje je pojas oko tankih žila
    iz kojeg su isključeni pikseli debelih žila.
    """
    t = target.astype(bool)
    if not t.any():
        return t, t
    skel = skeletonize(t)
    width = 2 * ndi.distance_transform_edt(t)
    thin_skel_value = np.where(skel, width < width_permille / 1000 * fov_diameter, False)
    _, (iy, ix) = ndi.distance_transform_edt(~skel, return_indices=True)
    thin = t & thin_skel_value[iy, ix]
    thick = t & ~thin
    region = ndi.binary_dilation(thin, iterations=dilation) & ~thick
    return thin, region


def thin_vessel_metrics(pred, target, fov, fov_diameter, width_permille, dilation) -> dict:
    thin, region = thin_vessel_masks(target, fov_diameter, width_permille, dilation)
    region = region & fov.astype(bool)
    if not thin.any():
        return {"thin_dice": float("nan"), "thin_recall": float("nan")}
    tp, fp, fn, _ = confusion(pred, thin, region)
    return {"thin_dice": 2 * tp / (2 * tp + fp + fn + EPS), "thin_recall": tp / (tp + fn + EPS)}
