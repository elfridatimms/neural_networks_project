"""Postavke eksperimenta: configs/base.yaml + datoteka eksperimenta + izmjene iz naredbenog retka.

Putanje koje u konfiguraciji nisu zadane (null) preuzimaju se iz config.py.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from config import DATA_DIR, PROJECT_DIR, SPLITS_DIR

BASE = PROJECT_DIR / "configs" / "base.yaml"


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _set(cfg: dict, dotted: str, value: str) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = yaml.safe_load(value)


def load_config(path: str | None, overrides: list[str] | None = None) -> dict:
    """overrides: popis oblika "train.lr=0.0003"."""
    cfg = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    if path:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    for item in overrides or []:
        key, _, value = item.partition("=")
        _set(cfg, key.strip(), value.strip())
    cfg["data"]["root"] = str(cfg["data"]["root"] or DATA_DIR)
    cfg["data"]["split_csv"] = str(cfg["data"]["split_csv"] or SPLITS_DIR / "split.csv")
    cfg["output_dir"] = str(cfg["output_dir"] or PROJECT_DIR / "results" / "final")
    return cfg


def run_dir(cfg: dict) -> Path:
    """Mapa jednog treniranja: <output_dir>/<name>/seed<seed>."""
    return Path(cfg["output_dir"]) / cfg["name"] / f"seed{cfg['seed']}"


def save_config(cfg: dict, path: Path) -> None:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
