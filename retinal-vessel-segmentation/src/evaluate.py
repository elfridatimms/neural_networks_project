"""Vrednovanje istreniranog modela na cijelim slikama.

    python src/evaluate.py --run results/runs/e1_unet_rgb --split val

Zapisuje u mapu eksperimenta:
    metrics_<split>.csv   metrike za svaku sliku
    summary_<split>.csv   prosjeci: ukupno i po grupama (izvor, kategorija, ...)
    qualitative_<split>/  primjeri: najbolje i najlošije slike (bijelo = pogodak,
                          crveno = lažno pozitivno, plavo = lažno negativno)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from device import get_device
import torch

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
    ap.add_argument("--run", required=True, help="mapa eksperimenta, npr. results/runs/e1_unet_rgb")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    run = Path(args.run)
    cfg = load_config(str(run / "config.yaml"), args.set)
    inf, ev = cfg["inference"], cfg["evaluation"]
    device = get_device(cfg.get("device"))
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"

    model = build_model(cfg).to(device)
    state = torch.load(run / args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    dataset = FullImageDataset(cfg, args.split)

    rows, kept = [], {}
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
        kept[i] = (pred, mask, fov)  # bool/uint8 maske; za najbolje i najlošije primjere
        if len(kept) > 4 * ev["n_qualitative"]:  # ograničenje memorije
            order = sorted(kept, key=lambda j: rows[j]["dice"])
            keep = set(order[:ev["n_qualitative"]] + order[-ev["n_qualitative"]:])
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
    order = sorted(kept, key=lambda j: rows[j]["dice"])
    for tag, idxs in (("najlosiji", order[:half]), ("najbolji", order[-half:])):
        for j in idxs:
            name = dataset.df.iloc[j]["id"]
            rgb = cv2.cvtColor(error_map(*kept[j]), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(qdir / f"{tag}_{name}_dice{rows[j]['dice']:.3f}.png"), rgb)


if __name__ == "__main__":
    main()
