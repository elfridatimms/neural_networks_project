"""Treniranje jednog eksperimenta s jednim sjemenom.

    python src/train.py --config configs/e3_resnet34.yaml
    python src/train.py --config configs/e3_resnet34.yaml --set seed=1 train.epochs=40

Rezultati idu u <output_dir>/<name>/seed<seed>/. Ako ondje već postoji last.pt, treniranje se
nastavlja od zadnje dovršene epohe (npr. nakon prekida sesije na Kaggleu); --restart kreće ispočetka.
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np

from device import autocast, get_device  # prije ostalih modula: postavlja MPS fallback
import torch
from torch.utils.data import DataLoader

from run_config import load_config, run_dir, save_config
from dataset import FullImageDataset, PatchDataset
from inference import predict_full_image
from losses import BCEDiceLoss
from metrics import basic_metrics
from models import build_model, count_parameters

FIELDS = ["epoch", "train_loss", "lr", "val_loss", "val_dice", "val_precision", "val_recall",
          "val_specificity", "time_s"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model, t: dict):
    if t["optimizer"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    if t["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    if t["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=0.9, weight_decay=t["weight_decay"])
    raise ValueError(f"Nepoznat optimizator: {t['optimizer']}")


@torch.no_grad()
def validate(model, dataset, cfg, device, amp) -> dict:
    """Srednje metrike po slici na cijelim slikama, unutar FOV-a, i gubitak na cijeloj slici."""
    inf, rows = cfg["inference"], []
    bw, dw = cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"]
    for i in range(len(dataset)):
        img, mask, fov, _ = dataset[i]
        prob = predict_full_image(model, img.to(device), cfg["data"]["patch_size"], inf["stride"],
                                  inf["batch_size"], amp).cpu()
        row = basic_metrics(prob.numpy() >= inf["threshold"], mask.numpy(), fov.numpy())
        # isti gubitak kao u treniranju, ali na spojenim vjerojatnostima cijele slike
        y = mask.float()
        p = prob.clamp(1e-6, 1 - 1e-6)
        bce = -(y * p.log() + (1 - y) * (1 - p).log()).mean()
        dice = (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        row["loss"] = float(bw * bce + dw * (1 - dice))
        rows.append(row)
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="izmjene, npr. seed=1 train.epochs=40")
    ap.add_argument("--restart", action="store_true", help="zanemari postojeći last.pt i kreni ispočetka")
    ap.add_argument("--time-limit-h", type=float, default=None,
                    help="uredno stani nakon toliko sati (nastavak sljedećim pokretanjem)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    t = cfg["train"]
    session_start = time.time()

    set_seed(cfg["seed"])
    device = get_device(cfg.get("device"))
    amp = bool(t["amp"]) and device.type == "cuda"
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = PatchDataset(cfg, "train")
    val_ds = FullImageDataset(cfg, "val", t["val_max_images"])
    loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, drop_last=True,
                        num_workers=cfg["data"]["num_workers"], pin_memory=device.type == "cuda",
                        persistent_workers=cfg["data"]["num_workers"] > 0)

    model = build_model(cfg).to(device)
    criterion = BCEDiceLoss(cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"])
    optimizer = build_optimizer(model, t)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"] * len(loader))
                 if t["scheduler"] == "cosine" else None)
    scaler = torch.amp.GradScaler(enabled=amp)

    history, last = out / "history.csv", out / "last.pt"
    start_epoch, best = 1, -1.0
    if last.exists() and not args.restart:
        state = torch.load(last, map_location=device, weights_only=False)
        if state["config"]["train"]["epochs"] != t["epochs"]:
            raise SystemExit(f"{last} je treniran s {state['config']['train']['epochs']} epoha, a sada je zadano "
                             f"{t['epochs']}. Raspored stope učenja ovisi o broju epoha: koristite --restart "
                             f"ili drugi naziv (--set name=...).")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler and state.get("scheduler"):
            scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best = state["epoch"] + 1, state["best"]
        # drugi niz slučajnih brojeva nakon nastavka, da se ne ponove isti izresci
        set_seed(cfg["seed"] + 1000 * start_epoch)
        if start_epoch > t["epochs"]:
            print(f"{out}: već dovršeno ({t['epochs']} epoha), najbolji validacijski Dice {best:.4f}")
            return
        print(f"Nastavak od epohe {start_epoch} ({last})")
    else:
        save_config(cfg, out / "config.yaml")
        with history.open("w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()

    print(f"{cfg['name']} (sjeme {cfg['seed']}): {count_parameters(model) / 1e6:.2f} M parametara, uređaj {device}, "
          f"mješovita preciznost {'da' if amp else 'ne'}, {len(train_ds.df)} slika za treniranje, "
          f"{len(val_ds)} za validaciju, {t['epochs']} epoha", flush=True)

    for epoch in range(start_epoch, t["epochs"] + 1):
        model.train()
        start, total = time.time(), 0.0
        for img, mask in loader:
            img, mask = img.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, amp):
                loss = criterion(model(img), mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler:
                scheduler.step()
            total += loss.item()
        row = {"epoch": epoch, "train_loss": round(total / len(loader), 5),
               "lr": optimizer.param_groups[0]["lr"]}

        if epoch % t["val_every"] == 0 or epoch == t["epochs"]:
            val = validate(model, val_ds, cfg, device, amp)
            row.update({f"val_{k}": round(v, 5) for k, v in val.items()})
            if val["dice"] > best:
                best = val["dice"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_dice": best, "config": cfg},
                           out / "best.pt")
        row["time_s"] = round(time.time() - start, 1)
        with history.open("a", newline="") as f:
            csv.DictWriter(f, FIELDS).writerow(row)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler else None, "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best, "config": cfg}, last)
        print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)

        elapsed_h = (time.time() - session_start) / 3600
        if args.time_limit_h and epoch < t["epochs"] and elapsed_h + row["time_s"] / 3600 * 1.5 > args.time_limit_h:
            print(f"Vremensko ograničenje: stajem nakon epohe {epoch}. Isto pokretanje nastavlja od epohe {epoch + 1}.")
            raise SystemExit(3)

    print(f"Najbolji validacijski Dice: {best:.4f} ({out / 'best.pt'})")


if __name__ == "__main__":
    main()
