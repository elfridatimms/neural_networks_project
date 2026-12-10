"""Treniranje jednog eksperimenta.

    python src/train.py --config configs/e1_unet_rgb.yaml
    python src/train.py --config configs/e1_unet_rgb.yaml --set train.lr=0.0003 train.epochs=20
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

from run_config import load_config, save_config
from dataset import FullImageDataset, PatchDataset
from inference import predict_full_image
from losses import BCEDiceLoss
from metrics import basic_metrics
from models import build_model, count_parameters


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
    """Srednje metrike po slici na cijelim slikama, unutar FOV-a."""
    inf, rows = cfg["inference"], []
    for i in range(len(dataset)):
        img, mask, fov, _ = dataset[i]
        prob = predict_full_image(model, img.to(device), cfg["data"]["patch_size"], inf["stride"],
                                  inf["batch_size"], amp).cpu().numpy()
        rows.append(basic_metrics(prob >= inf["threshold"], mask.numpy(), fov.numpy()))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="izmjene, npr. train.lr=0.0003")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    t = cfg["train"]

    set_seed(cfg["seed"])
    device = get_device(cfg.get("device"))
    amp = bool(t["amp"]) and device.type == "cuda"
    out = Path(cfg["output_dir"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")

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
    print(f"{cfg['name']}: {count_parameters(model) / 1e6:.2f} M parametara, uređaj {device}, "
          f"{len(train_ds.df)} slika za treniranje, {len(val_ds)} za validaciju")

    history = out / "history.csv"
    fields = ["epoch", "train_loss", "lr", "val_dice", "val_precision", "val_recall", "val_specificity", "time_s"]
    with history.open("w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()

    best = -1.0
    for epoch in range(1, t["epochs"] + 1):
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
            csv.DictWriter(f, fields).writerow(row)
        print("  ".join(f"{k}={v}" for k, v in row.items()))

    torch.save({"model": model.state_dict(), "epoch": t["epochs"], "config": cfg}, out / "last.pt")
    print(f"Najbolji validacijski Dice: {best:.4f} ({out / 'best.pt'})")


if __name__ == "__main__":
    main()
