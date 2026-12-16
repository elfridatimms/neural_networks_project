"""Krivulje učenja za izvještaj: gubitak i validacijski Dice po epohama, prosjek po sjemenima.

    python src/figures.py
    python src/figures.py --experiments e1_unet_rgb e3_resnet34 --out results/figures/krivulje_ucenja.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import PROJECT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(PROJECT_DIR / "results" / "final"))
    ap.add_argument("--experiments", nargs="*", default=None)
    ap.add_argument("--out", default=str(PROJECT_DIR / "results" / "figures" / "krivulje_ucenja.pdf"))
    args = ap.parse_args()
    runs = Path(args.runs)

    names = args.experiments or sorted(p.name for p in runs.iterdir() if p.is_dir())
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = [("train_loss", "Gubitak na skupu za treniranje"), ("val_loss", "Validacijski gubitak"),
              ("val_dice", "Validacijski Dice")]
    for name in names:
        files = sorted((runs / name).glob("seed*/history.csv")) or sorted((runs / name).glob("history.csv"))
        if not files:
            continue
        hist = pd.concat([pd.read_csv(f).assign(seed=f.parent.name) for f in files])
        for ax, (col, _) in zip(axes, panels):
            if col not in hist.columns:
                continue
            g = hist.dropna(subset=[col]).groupby("epoch")[col]
            mean, std = g.mean(), g.std(ddof=0)
            line, = ax.plot(mean.index, mean.values, marker="o" if col != "train_loss" else None, ms=3,
                            label=f"{name} (n={len(files)})")
            ax.fill_between(mean.index, mean - std, mean + std, alpha=0.2, color=line.get_color())
    for ax, (_, title) in zip(axes, panels):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoha")
        ax.grid(alpha=0.3)
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"Spremljeno: {out} i {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
