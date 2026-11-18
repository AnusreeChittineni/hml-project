"""FSC-147 (Ranjan et al. 2021) / FSC-133. Manual download required.

Download from https://github.com/cvlab-stonybrook/LearningToCountEverything and set `root` to
the folder containing annotation_FSC147_384.json, ImageClasses_FSC147.txt and images_384_VarV2/.
FSC counts start at 7, so this dataset extends the number range (`count_range`, default 7-30)
rather than covering 1-9.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image

from ..config import rel, resolve
from ..stimuli.cues import point_cues
from .common import balance


def load(dcfg, root, numbers, seed):
    base = resolve(dcfg["root"]) if dcfg.get("root") else root
    ann_p = base / "annotation_FSC147_384.json"
    if not ann_p.exists():
        raise FileNotFoundError(f"FSC-147 annotations not found at {ann_p}; see numsense/datasets/fsc147.py")
    ann = json.loads(ann_p.read_text())
    classes = {}
    cls_p = base / "ImageClasses_FSC147.txt"
    if cls_p.exists():
        for line in cls_p.read_text().splitlines():
            if "\t" in line:
                k, v = line.split("\t", 1)
                classes[k] = v.strip()
    lo, hi = dcfg.get("count_range", [7, 30])
    img_dir = base / dcfg.get("image_dir", "images_384_VarV2")
    rows = []
    for name, a in ann.items():
        n = len(a["points"])
        if not lo <= n <= hi:
            continue
        p = img_dir / name
        if not p.exists():
            continue
        with Image.open(p) as im:
            w, h = im.size
        xy = np.array(a["points"], dtype=float) / np.array([w, h])
        rows.append(dict(image_path=rel(p), format="set", condition="natural_fsc147", number=n,
                         category=classes.get(name, "objects"), **point_cues(xy)))
    df = pd.DataFrame(rows)
    return balance(df, "number", dcfg.get("per_number", 20), seed)
