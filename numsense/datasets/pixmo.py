"""PixMo-Count (HF: allenai/pixmo-count): web image URLs + count + point labels.

Images are fetched from their original (mostly Flickr) URLs; dead links are dropped.
Flickr re-encodes images, so the bytes rarely match the published sha256 even when the photo
is unchanged. Verification is therefore off by default (`verify_sha: true` to enforce it).
Point labels give approximate convex-hull / density cues for the natural images.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from ..config import rel
from ..stimuli.cues import point_cues
from .common import balance, download_images


def load(dcfg: dict, root, numbers, seed) -> pd.DataFrame:
    from datasets import load_dataset

    split = dcfg.get("split", "test")
    ds = load_dataset(dcfg.get("hf_id", "allenai/pixmo-count"), split=split).to_pandas()
    ds = ds[ds["count"] >= 1]
    if dcfg.get("restrict_to_numbers", True):
        ds = ds[ds["count"].isin(numbers)]
    ds = balance(ds, "count", dcfg.get("per_number"), seed)
    if dcfg.get("max_items"):
        ds = ds.sample(min(len(ds), dcfg["max_items"]), random_state=seed)
    ds = ds.reset_index(drop=True)
    jobs = [(r["image_url"], root / "images" / f"{r['image_sha256'][:16]}.jpg", r["image_sha256"] if dcfg.get("verify_sha", False) else None)
            for r in ds.to_dict("records")]
    print(f"[pixmo] downloading {len(jobs)} images from source URLs (some will be gone) ...")
    # keep original resolution so pixel-coordinate points can be normalised by the true size
    ok = download_images(jobs, workers=dcfg.get("workers", 4), max_side=None)
    rows = []
    for r, (_, p, _), good in zip(ds.to_dict("records"), jobs, ok):
        if not good:
            continue
        row = dict(image_path=rel(p), format="set", condition="natural_pixmo", number=int(r["count"]), category=r["label"])
        pts = r["points"]
        if isinstance(pts, dict):  # HF sequence-of-struct -> {"x": [...], "y": [...]}
            xy = np.column_stack([np.asarray(pts["x"], float), np.asarray(pts["y"], float)]) if len(pts["x"]) else None
        elif pts is not None and len(pts):
            xy = np.array([[q["x"], q["y"]] for q in pts], dtype=float)
        else:
            xy = None
        if xy is not None and len(xy):
            # PixMo points: assume pixel coords when any coord > 100, else percentages.
            if xy.max() > 100.5:
                with Image.open(p) as im:
                    w, h = im.size
                xy = xy / np.array([w, h], dtype=float)
            else:
                xy = xy / 100.0
            row.update(point_cues(xy))
        rows.append(row)
    print(f"[pixmo] kept {len(rows)}/{len(jobs)}")
    return pd.DataFrame(rows)
