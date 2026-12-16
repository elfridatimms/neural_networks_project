"""Vrednovanje istreniranog modela na cijelim slikama.

    python src/evaluate.py --run results/final/e3_resnet34/seed42 --split val

Zapisuje u mapu treniranja:
    metrics_<split>.csv   metrike za svaku sliku
    summary_<split>.csv   prosjeci: ukupno i po grupama (izvor, bolest, kvaliteta, ...)
    qualitative_<split>/  najbolji i najlošiji primjeri kao paneli: ulaz mreže | referentna maska |
                          predviđanje | pogreške (bijelo = pogodak, crveno = lažno pozitivno,
                          plavo = lažno negativno). Slike navedene u --ids spremaju se uvijek.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from device import get_device
import torch

from config import DATA_DIR, SPLITS_DIR
from run_config import load_config
from dataset import FullImageDataset
from inference import predict_full_image
from metrics import basic_metrics, pr_auc, thin_vessel_metrics
from models import build_model
from preprocessing import fov_diameter

METRICS = ["dice", "precision", "recall", "specificity", "pr_auc", "thin_dice", "thin_recall"]


def error_map(pred: np.ndarray, target: np.ndarray, fov: np.ndarray) -> np.ndarray:
    p, t = pred.astype(bool), target.astype(bool)
    out = np.zeros((*p.shape, 3), np.uint8)
    out[p & t] = (255, 255, 255)
    out[p & ~t] = (255, 0, 0)
    out[~p & t] = (0, 0, 255)
    out[~fov.astype(bool)] = (40, 40, 40)
    return out


def panel(img: np.ndarray, pred: np.ndarray, target: np.ndarray, fov: np.ndarray, size: int = 512) -> np.ndarray:
    """Četiri sličice jedna do druge (RGB, uint8), smanjene na size x size."""
    x = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    x = np.repeat(x, 3, axis=2) if x.shape[2] == 1 else x
    tiles = [x, np.repeat((target * 255).astype(np.uint8)[..., None], 3, axis=2),
             np.repeat((pred * 255).astype(np.uint8)[..., None], 3, axis=2), error_map(pred, target, fov)]
    tiles = [cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) for t in tiles]
    gap = np.full((size, 6, 3), 255, np.uint8)
    out = [tiles[0]]
    for t in tiles[1:]:
        out += [gap, t]
    return np.concatenate(out, axis=1)


def summarise(df: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    parts = [df[METRICS].mean().to_frame().T.assign(group="ukupno", value="sve", n=len(df))]
    for col in group_columns:
        if col in df.columns:
            g = df.groupby(col)[METRICS].mean().reset_index().rename(columns={col: "value"})
            g["n"] = df.groupby(col).size().values
            g["value"] = g["value"].astype(str)
            parts.append(g.assign(group=col))
    return pd.concat(parts, ignore_index=True)[["group", "value", "n", *METRICS]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="mapa treniranja, npr. results/final/e3_resnet34/seed42")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--ids", nargs="*", default=[], help="id-evi slika čiji se panel sprema bez obzira na Dice")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = load_config(str(run / "config.yaml"), args.set)
    if not Path(cfg["data"]["root"]).exists():  # treniranje je bilo na drugom računalu (npr. Kaggle)
        cfg["data"]["root"], cfg["data"]["split_csv"] = str(DATA_DIR), str(SPLITS_DIR / "split.csv")
    inf, ev = cfg["inference"], cfg["evaluation"]
    device = get_device(cfg.get("device"))
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"

    model = build_model(cfg).to(device)
    state = torch.load(run / args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    dataset = FullImageDataset(cfg, args.split)

    rows, kept, forced = [], {}, set()
    for i in range(len(dataset)):
        img, mask, fov, _ = dataset[i]
        prob = predict_full_image(model, img.to(device), cfg["data"]["patch_size"], inf["stride"],
                                  inf["batch_size"], amp).cpu().numpy()
        mask, fov = mask.numpy(), fov.numpy()
        pred = prob >= inf["threshold"]
        m = basic_metrics(pred, mask, fov)
        m["pr_auc"] = pr_auc(prob, mask, fov)
        m.update(thin_vessel_metrics(pred, mask, fov, fov_diameter(fov),
                                     ev["thin_width_permille"], ev["thin_region_dilation"]))
        rows.append(m)
        kept[i] = panel(img.numpy().transpose(1, 2, 0), pred, mask, fov)
        if dataset.df.iloc[i]["id"] in args.ids:
            forced.add(i)
        if len(kept) > 4 * ev["n_qualitative"] + len(forced):  # ograničenje memorije
            order = sorted(kept, key=lambda j: rows[j]["dice"])
            keep = set(order[:ev["n_qualitative"]] + order[-ev["n_qualitative"]:]) | forced
            kept = {j: v for j, v in kept.items() if j in keep}
        print(f"{i + 1}/{len(dataset)}  dice={m['dice']:.4f}", flush=True)

    df = pd.concat([dataset.df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    q = [c for c in ("q_illumination", "q_blur", "q_contrast") if c in df.columns]
    if q:  # FIVES: slika je "dobra" ako zadovoljava sva tri kriterija kvalitete; CHASE nema ocjene
        ok = (df[q] == 1).all(axis=1)
        df["kvaliteta"] = np.where(df[q].isna().any(axis=1), None, np.where(ok, "dobra", "losa"))
    df.to_csv(run / f"metrics_{args.split}.csv", index=False)
    summary = summarise(df, ev["group_columns"])
    summary.to_csv(run / f"summary_{args.split}.csv", index=False)
    print(summary.round(4).to_string(index=False))

    qdir = run / f"qualitative_{args.split}"
    qdir.mkdir(exist_ok=True)
    half = max(ev["n_qualitative"] // 2, 1)
    order = sorted((j for j in kept if j not in forced), key=lambda j: rows[j]["dice"])
    for tag, idxs in (("najlosiji", order[:half]), ("najbolji", order[-half:]), ("odabrani", sorted(forced))):
        for j in idxs:
            name = dataset.df.iloc[j]["id"]
            cv2.imwrite(str(qdir / f"{tag}_{name}_dice{rows[j]['dice']:.3f}.jpg"),
                        cv2.cvtColor(kept[j], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

if __name__ == "__main__":
    main()
