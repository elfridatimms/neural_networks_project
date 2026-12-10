"""Usporedna tablica svih eksperimenata (za izvještaj).

    python src/compare.py --split val

Ispisuje tablicu i sprema je u results/runs/usporedba_<split>.csv i .tex (LaTeX tablica).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import PROJECT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(PROJECT_DIR / "results" / "runs"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--group", default="ukupno", help="ukupno | dataset | category | ...")
    args = ap.parse_args()

    parts = []
    for f in sorted(Path(args.runs).glob(f"*/summary_{args.split}.csv")):
        s = pd.read_csv(f)
        s = s[s["group"] == args.group].assign(eksperiment=f.parent.name)
        parts.append(s)
    if not parts:
        raise SystemExit("Nema rezultata. Prvo pokrenite src.evaluate za svaki eksperiment.")
    table = pd.concat(parts, ignore_index=True).drop(columns=["group"])
    table = table[["eksperiment", *[c for c in table.columns if c != "eksperiment"]]]
    if args.group == "ukupno":
        table = table.drop(columns=["value"])
    print(table.round(4).to_string(index=False))
    stem = Path(args.runs) / f"usporedba_{args.split}" if args.group == "ukupno" \
        else Path(args.runs) / f"usporedba_{args.split}_{args.group}"
    table.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".tex").write_text(table.to_latex(index=False, float_format="%.3f"), encoding="utf-8")


if __name__ == "__main__":
    main()
