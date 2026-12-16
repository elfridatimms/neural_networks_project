"""Usporedna tablica eksperimenata: prosjek i standardna devijacija po sjemenima.

    python src/compare.py --split val
    python src/compare.py --split val --group kvaliteta
    python src/compare.py --runs results/runs --split val      # rezultati 3. termina (jedno sjeme)

Čita <runs>/<eksperiment>/seed*/summary_<split>.csv (ili stariji raspored bez mape sjemena) i sprema
<runs>/usporedba_<split>[_<grupa>].csv i .tex.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import PROJECT_DIR

METRICS = ["dice", "precision", "recall", "specificity", "pr_auc", "thin_dice", "thin_recall"]


def run_dirs(runs: Path, split: str, pattern: str) -> dict[str, list[Path]]:
    """{eksperiment: [mape treniranja]} za sve što ima datoteku po zadanom uzorku."""
    found: dict[str, list[Path]] = {}
    for exp in sorted(p for p in runs.iterdir() if p.is_dir()):
        seeds = sorted(d for d in exp.glob("seed*") if (d / pattern.format(split=split)).exists())
        if not seeds and (exp / pattern.format(split=split)).exists():
            seeds = [exp]  # raspored 3. termina: rezultati izravno u mapi eksperimenta
        if seeds:
            found[exp.name] = seeds
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(PROJECT_DIR / "results" / "final"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--group", default="ukupno", help="ukupno | dataset | disease | kvaliteta | ...")
    args = ap.parse_args()
    runs = Path(args.runs)

    rows = []
    for exp, dirs in run_dirs(runs, args.split, "summary_{split}.csv").items():
        parts = []
        for d in dirs:
            s = pd.read_csv(d / f"summary_{args.split}.csv")
            parts.append(s[s["group"] == args.group].assign(seed=d.name))
        s = pd.concat(parts, ignore_index=True)
        for value, g in s.groupby("value", sort=False):
            row = {"eksperiment": exp, "value": value, "n_slika": int(g["n"].iloc[0]), "n_sjemena": len(g)}
            for m in METRICS:
                row[m] = g[m].mean()
                row[f"{m}_std"] = g[m].std(ddof=1) if len(g) > 1 else float("nan")
            rows.append(row)
    if not rows:
        raise SystemExit(f"Nema rezultata u {runs}. Prvo pokrenite src/evaluate.py za svako treniranje.")
    table = pd.DataFrame(rows)
    if args.group == "ukupno":
        table = table.drop(columns=["value"])

    def fmt(r, m):
        return f"{r[m]:.3f}" if pd.isna(r[f"{m}_std"]) else f"{r[m]:.3f} ± {r[f'{m}_std']:.3f}"
    pretty = table[[c for c in table.columns if c not in METRICS and not c.endswith("_std")]].copy()
    for m in METRICS:
        pretty[m] = table.apply(lambda r: fmt(r, m), axis=1)
    print(pretty.to_string(index=False))

    stem = runs / (f"usporedba_{args.split}" if args.group == "ukupno" else f"usporedba_{args.split}_{args.group}")
    table.to_csv(stem.with_suffix(".csv"), index=False)
    tex = pretty.copy()
    for m in METRICS:
        tex[m] = tex[m].str.replace("±", r"$\pm$").str.replace(".", ",", regex=False)
    stem.with_suffix(".tex").write_text(tex.to_latex(index=False, escape=False), encoding="utf-8")


if __name__ == "__main__":
    main()
