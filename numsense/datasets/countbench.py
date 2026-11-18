"""CountBenchQA (HF: vikhyatk/CountBenchQA): 491 LAION images, counts 2-10, with questions."""
from __future__ import annotations

import re

import pandas as pd
from tqdm import tqdm

from ..config import rel
from .common import save_image

_Q = re.compile(r"how many (.+?) (?:are|is) ", re.I)


def load(dcfg: dict, root, numbers, seed) -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset(dcfg.get("hf_id", "vikhyatk/CountBenchQA"), split="test")
    rows = []
    max_items = dcfg.get("max_items")
    for i, ex in enumerate(tqdm(ds, desc="countbench")):
        if max_items and len(rows) >= max_items:
            break
        n = int(ex["number"])
        if dcfg.get("restrict_to_numbers", False) and n not in numbers:
            continue
        m = _Q.search(ex.get("question") or "")
        cat = m.group(1).strip() if m else "objects"
        p = root / "images" / f"{i:04d}.jpg"
        if not p.exists():
            save_image(ex["image"], p)
        rows.append(dict(image_path=rel(p), format="set", condition="natural_countbench", number=n,
                         category=cat, question=ex.get("question"), caption=ex.get("text")))
    return pd.DataFrame(rows)
