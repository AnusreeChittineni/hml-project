"""Your own images (e.g. staged classroom photos), listed in a CSV.

Required columns: image_path (relative to the CSV or absolute), format (set|digit|word|scene),
number. Optional: condition (default "own_photos"), category, symbol_number, set_number.
Blur faces before adding photos of people.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import rel, resolve


def load(dcfg, root, numbers, seed):
    csv = resolve(dcfg["manifest"])
    df = pd.read_csv(csv)
    missing = {"image_path", "format", "number"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv} is missing columns {missing}")
    df["image_path"] = [rel(Path(p) if Path(p).is_absolute() else csv.parent / p) for p in df["image_path"]]
    if "condition" not in df:
        df["condition"] = dcfg.get("condition", "own_photos")
    if "category" not in df:
        df["category"] = "objects"
    return df
