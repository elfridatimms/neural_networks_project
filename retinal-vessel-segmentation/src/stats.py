"""Statistička usporedba eksperimenata po slikama (upareni Wilcoxonov test).

    python src/stats.py --split val --reference e1_unet_rgb
    python src/stats.py --split val --pairs e2_clahe_gamma:e3_resnet34 e3_resnet34_scratch:e3_resnet34

Za svaki eksperiment metrika slike je prosjek po sjemenima, pa se dva eksperimenta uspoređuju na istim
slikama. Test govori je li razlika dosljedna po slikama; ne zamjenjuje više sjemena, koja pokazuju
koliko rezultat varira od treniranja do treniranja.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from compare import run_dirs
from config import PROJECT_DIR


def per_image(dirs: list[Path], split: str, metric: str) -> pd.Series:
    """Metrika po slici, uprosječena po sjemenima (indeks: id slike)."""
    cols = [pd.read_csv(d / f"metrics_{split}.csv").set_index("id")[metric] for d in dirs]
    return pd.concat(cols, axis=1).mean(axis=1)


def bootstrap_ci(diff: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(PROJECT_DIR / "results" / "final"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--metric", default="dice")
    ap.add_argument("--reference", default=None, help="usporedi sve eksperimente s ovim")
    ap.add_argument("--pairs", nargs="*", default=[], help="parovi oblika a:b (razlika = b - a)")
    args = ap.parse_args()
    runs = Path(args.runs)

    found = run_dirs(runs, args.split, "metrics_{split}.csv")
    pairs = [tuple(p.split(":")) for p in args.pairs]
    if args.reference:
        pairs += [(args.reference, e) for e in found if e != args.reference]
    if not pairs:  # sve kombinacije
        names = list(found)
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]

    rows = []
    for a, b in pairs:
        if a not in found or b not in found:
            raise SystemExit(f"Nema rezultata za '{a}' ili '{b}' u {runs}. Dostupno: {list(found)}")
        xa, xb = per_image(found[a], args.split, args.metric), per_image(found[b], args.split, args.metric)
        both = pd.concat([xa, xb], axis=1, join="inner").dropna()
        d = (both.iloc[:, 1] - both.iloc[:, 0]).to_numpy()
        lo, hi = bootstrap_ci(d)
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        rows.append({"a": a, "b": b, "n_slika": len(d), "sjemena_a": len(found[a]), "sjemena_b": len(found[b]),
                     f"{args.metric}_a": both.iloc[:, 0].mean(), f"{args.metric}_b": both.iloc[:, 1].mean(),
                     "razlika_b_minus_a": d.mean(), "ci95_od": lo, "ci95_do": hi,
                     "udio_slika_b_bolji": float((d > 0).mean()), "p_wilcoxon": p})
    table = pd.DataFrame(rows)
    # Holmova korekcija za višestruke usporedbe
    order = np.argsort(table["p_wilcoxon"].to_numpy())
    adj, running = np.empty(len(table)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, table["p_wilcoxon"].iloc[i] * (len(table) - rank)))
        adj[i] = running
    table["p_holm"] = adj
    with pd.option_context("display.width", 200, "display.float_format", lambda v: f"{v:.4g}"):
        print(table.to_string(index=False))
    table.to_csv(runs / f"statistika_{args.split}_{args.metric}.csv", index=False)


if __name__ == "__main__":
    main()
