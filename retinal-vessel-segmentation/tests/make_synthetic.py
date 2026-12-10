"""Sintetički skup za provjeru da cijeli postupak radi (ne služi za rezultate).

    python tests/make_synthetic.py --out /tmp/data_synth
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data_synth")
ap.add_argument("--size", type=int, default=256)
args = ap.parse_args()

rng = np.random.default_rng(0)
out = Path(args.out)
(out / "images").mkdir(parents=True, exist_ok=True)
(out / "masks").mkdir(exist_ok=True)
rows = []
plan = [("train", 8), ("val", 4), ("test", 4)]
for split, n in plan:
    for i in range(n):
        small = i % 4 == 3                      # svaka četvrta slika upola manja ("CHASE")
        s = args.size // 2 if small else args.size
        mask = np.zeros((s, s), np.uint8)
        for _ in range(6):
            p = rng.integers(0, s, 4)
            cv2.line(mask, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), 255, int(rng.integers(1, 5)))
        fov = np.zeros((s, s), np.uint8)
        cv2.circle(fov, (s // 2, s // 2), s // 2 - 2, 255, -1)
        mask &= fov
        img = np.full((s, s, 3), (30, 90, 170), np.float32)          # BGR: crvenkasta pozadina
        img[mask > 0] *= 0.6
        img += rng.normal(0, 6, img.shape)
        img = np.clip(img, 5, 255).astype(np.uint8) * (fov[..., None] > 0)
        name = f"{split}_{i:02d}.png"
        cv2.imwrite(str(out / "images" / name), img)
        cv2.imwrite(str(out / "masks" / name), mask)
        q = float("nan") if small else float(i % 2)
        rows.append({"id": name[:-4], "dataset": "CHASE_DB1" if small else "FIVES",
                     "disease": ["AMD", "normalno", "DR", "glaukom"][i % 4],
                     "q_illumination": q, "q_blur": 1.0 if not small else q, "q_contrast": 1.0 if not small else q,
                     "image": f"images/{name}", "mask": f"masks/{name}", "split": split})
pd.DataFrame(rows).to_csv(out / "split.csv", index=False)
print(f"Zapisano {len(rows)} slika u {out}")
