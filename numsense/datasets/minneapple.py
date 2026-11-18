"""MinneApple counting patches (Hani et al. 2020). Manual download required.

Get the counting split from https://conservancy.umn.edu/handle/11299/206575 and set `root` to
a folder laid out as <root>/<count>/<image>.png (one sub-folder per apple count, which is how
the counting training patches are distributed). Clustered, occluded fruit.
"""
from __future__ import annotations

import pandas as pd

from ..config import rel, resolve
from .common import balance


def load(dcfg, root, numbers, seed):
    base = resolve(dcfg["root"]) if dcfg.get("root") else root
    rows = []
    for sub in sorted(p for p in base.iterdir() if p.is_dir() and p.name.isdigit()):
        n = int(sub.name)
        if n < 1:
            continue
        for img in sorted(sub.glob("*")):
            if img.suffix.lower() in (".png", ".jpg", ".jpeg"):
                rows.append(dict(image_path=rel(img), format="set", condition="natural_minneapple",
                                 number=n, category="apples"))
    if not rows:
        raise FileNotFoundError(f"no <count>/ sub-folders with images under {base}")
    return balance(pd.DataFrame(rows), "number", dcfg.get("per_number", 50), seed)
