"""Real-world datasets, each converted to the shared manifest format.

Natural SETS (objects to count)
  countbench   CountBenchQA (Paiss et al. 2023) - 491 web images, counts 2-10. Auto-download (HF).
  pixmo_count  PixMo-Count (Ai2 2024) - web images with point labels, counts 0-10+. Auto (HF + image URLs).
  coco         COCO val2017 per-category counts (objects among distractors). Auto-download (~250 MB ann).
  fsc147       FSC-147 (Ranjan et al. 2021) - dense counts 7+. Manual download, then point `root` at it.
  minneapple   MinneApple counting patches (Hani et al. 2020). Manual download.
Natural SYMBOLS (digits)
  mnist        handwritten digits. Auto-download (torchvision).
  svhn         Street View House Numbers, photographed digits. Auto-download (torchvision).
Your own photos
  folder       a CSV of image_path, format, number[, category, condition]. For classroom photos.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from ..config import external_dir, rel
from . import coco, countbench, digits, folder, fsc147, minneapple, pixmo

LOADERS = {
    "countbench": countbench.load,
    "pixmo_count": pixmo.load,
    "coco": coco.load,
    "fsc147": fsc147.load,
    "minneapple": minneapple.load,
    "mnist": digits.load_mnist,
    "svhn": digits.load_svhn,
    "folder": folder.load,
}


def fetch_all(cfg: dict, force: bool = False) -> pd.DataFrame:
    frames = []
    for name, dcfg in (cfg.get("datasets") or {}).items():
        if not dcfg or not dcfg.get("enabled", False):
            continue
        if name not in LOADERS:
            raise KeyError(f"unknown dataset {name}; choose from {sorted(LOADERS)}")
        d = external_dir(name)
        sig = json.dumps({"cfg": dcfg, "numbers": cfg["numbers"], "seed": cfg["seed"]}, sort_keys=True, default=str)
        man = d / f"manifest_{hashlib.md5(sig.encode()).hexdigest()[:10]}.csv"
        if man.exists() and not force:
            print(f"[data] reusing {name}: {rel(man)}")
            df = pd.read_csv(man)
        else:
            print(f"[data] building {name} ...")
            df = LOADERS[name](dcfg, d, cfg["numbers"], cfg["seed"])
            if df is None or df.empty:
                print(f"[data] {name}: no rows (check its config / download)")
                continue
            df["source"] = name
            df["unit"] = df["format"] + "/" + df["condition"]
            df.to_csv(man, index=False)
            print(f"[data] {name}: {len(df)} images -> {rel(man)}")
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
