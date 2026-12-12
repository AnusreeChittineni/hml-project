"""PixMo-Count (HF: allenai/pixmo-count): web image URLs + count + point labels.

Images are fetched from their original (mostly Flickr) URLs; dead links are dropped.
Flickr re-encodes images, so the bytes rarely match the published sha256 even when the photo
is unchanged. Verification is therefore off by default (`verify_sha: true` to enforce it).
Point labels give approximate convex-hull / density cues for the natural images.

`layouts: true` (split: train) builds the H3 photo set: grouped vs scattered layouts at matched counts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from ..config import rel
from ..stimuli.cues import point_cues, size_spacing
from .common import balance, download_images


def _xy(pts) -> np.ndarray | None:
    if isinstance(pts, dict):
        return np.column_stack([np.asarray(pts["x"], float), np.asarray(pts["y"], float)]) if len(pts["x"]) else None
    return np.array([[q["x"], q["y"]] for q in pts], dtype=float) if pts is not None and len(pts) else None


def select_layouts(ds: pd.DataFrame, dcfg: dict, seed: int) -> pd.DataFrame:
    """Split photos into grouped and scattered layouts from their labelled object positions (H3).

    grouped: gap_score >= grouped_min (every object in a group of 2+, groups clearly separated)
    scattered: gap_score == 1 (no such grouping exists)
    Photos in between are left out. Both layouts get the same number of photos per count, and the same
    number showing people, because people dominate PixMo-Count."""
    from .layout import gap_score

    ds = ds[ds["count"].isin(dcfg.get("counts", [4, 5, 6, 7, 8, 9]))].copy()
    s = [gap_score(_xy(p)) for p in ds["points"]]
    ds["gap_score"], ds["n_groups"] = [a for a, _ in s], [b for _, b in s]
    ds["layout"] = np.where(ds["gap_score"] >= dcfg.get("grouped_min", 1.5), "grouped",
                            np.where(ds["gap_score"] <= 1.0, "scattered", "between"))
    ds["people"] = ds["label"].eq("people")
    ds = ds.drop_duplicates("image_url")
    out = []
    for _, d in ds.groupby("count"):
        g = d[d["layout"] == "grouped"]
        g = g.sample(min(len(g), dcfg.get("per_layout", 120)), random_state=seed)
        out.append(g)
        for ppl, gg in g.groupby("people"):
            pool = d[(d["layout"] == "scattered") & (d["people"] == ppl)]
            out.append(pool.sample(min(len(pool), len(gg)), random_state=seed))
    return pd.concat(out).reset_index(drop=True)


def _load_layouts(ds: pd.DataFrame, dcfg: dict, root, seed: int) -> pd.DataFrame:
    sel = select_layouts(ds, dcfg, seed)
    jobs = [(r["image_url"], root / "images" / f"{r['image_sha256'][:16]}.jpg", None) for r in sel.to_dict("records")]
    print(f"[pixmo] layouts: downloading {len(jobs)} photos from source URLs (some will be gone) ...")
    sel = sel[np.array(download_images(jobs, workers=dcfg.get("workers", 4), max_side=None), dtype=bool)]
    keep = []  # dead links: trim back to equal numbers per count x people x layout
    for _, d in sel.groupby(["count", "people"]):
        k = d["layout"].value_counts().reindex(["grouped", "scattered"]).fillna(0).min()
        keep += [g.sample(int(k), random_state=seed) for _, g in d.groupby("layout")]
    rows = []
    for r in pd.concat(keep).to_dict("records"):
        p = root / "images" / f"{r['image_sha256'][:16]}.jpg"
        with Image.open(p) as im:
            side = max(im.size)
        # positions in model-input pixels (images are letterboxed to 224): hull -> spacing covariate
        cues = point_cues(_xy(r["points"]) * 224.0 / side)
        n = int(r["count"])
        rows.append(dict(image_path=rel(p), format="set", condition=f"photo_{r['layout']}", number=n, item="photo",
                         arrangement=r["layout"], category=r["label"], gap_score=r["gap_score"],
                         n_groups=r["n_groups"], **cues, log_spacing=size_spacing(cues, n)["log_spacing"]))
    df = pd.DataFrame(rows).sort_values(["arrangement", "number", "image_path"]).reset_index(drop=True)
    df["yoke"] = df.groupby(["arrangement", "number"]).cumcount()
    print(f"[pixmo] kept {len(df)}/{len(jobs)} photos")
    print(df.groupby(["arrangement", "number"]).size().unstack().to_string())
    return df


def load(dcfg: dict, root, numbers, seed) -> pd.DataFrame:
    from datasets import load_dataset

    split = dcfg.get("split", "test")
    ds = load_dataset(dcfg.get("hf_id", "allenai/pixmo-count"), split=split).to_pandas()
    ds = ds[ds["count"] >= 1]
    if dcfg.get("layouts"):
        return _load_layouts(ds, dcfg, root, seed)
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
