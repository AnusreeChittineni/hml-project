"""COCO val2017 per-category counts: natural sets embedded among other object categories.

For each (image, category) we know the exact count of that category (non-crowd instances)
and how many *other* objects are present, which directly tests H7 (does the number signal
track the target category or overall clutter?). Classroom-relevant categories are the default.

Needs instances_val2017.json. Set `ann_file` to an existing copy, or `download: true` to
fetch annotations_trainval2017.zip (~250 MB) from cocodataset.org.
"""
from __future__ import annotations

import json
import zipfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from ..config import rel, resolve
from ..stimuli.cues import point_cues
from .common import balance, download_file, download_images

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
DEFAULT_CATS = ["person", "book", "chair", "cup", "bottle", "apple", "orange", "banana",
                "donut", "sports ball", "teddy bear", "scissors", "clock", "potted plant"]


def _ann_path(dcfg, root):
    if dcfg.get("ann_file"):
        return resolve(dcfg["ann_file"])
    p = root / "annotations" / "instances_val2017.json"
    if p.exists():
        return p
    if not dcfg.get("download", False):
        raise FileNotFoundError("COCO: set datasets.coco.ann_file, or datasets.coco.download: true")
    z = download_file(ANN_URL, root / "annotations_trainval2017.zip")
    with zipfile.ZipFile(z) as zf:
        zf.extract("annotations/instances_val2017.json", root)
    return p


def load(dcfg, root, numbers, seed):
    ann = json.loads(_ann_path(dcfg, root).read_text())
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    want = set(dcfg.get("categories") or DEFAULT_CATS)
    imgs = {im["id"]: im for im in ann["images"]}
    per_img = defaultdict(list)
    crowd = set()
    for a in ann["annotations"]:
        if a.get("iscrowd"):
            crowd.add((a["image_id"], a["category_id"]))
        per_img[a["image_id"]].append(a)
    recs = []
    for iid, anns in per_img.items():
        counts = Counter(a["category_id"] for a in anns if not a.get("iscrowd"))
        im = imgs[iid]
        for cid, n in counts.items():
            name = cats[cid]
            if name not in want or n not in numbers or (iid, cid) in crowd:
                continue
            boxes = [a["bbox"] for a in anns if a["category_id"] == cid and not a.get("iscrowd")]
            cxy = np.array([[(b[0] + b[2] / 2) / im["width"], (b[1] + b[3] / 2) / im["height"]] for b in boxes])
            area = sum(b[2] * b[3] for b in boxes) / (im["width"] * im["height"])
            recs.append(dict(image_id=iid, url=im["coco_url"], number=n, category=name,
                             distractor_number=len(anns) - n, n_categories=len(counts),
                             total_area=area, **point_cues(cxy)))
    df = pd.DataFrame(recs)
    df = balance(df, "number", dcfg.get("per_number", 30), seed)
    jobs = [(r.url, root / "images" / f"{r.image_id:012d}.jpg", None) for r in df.itertuples()]
    ok = download_images(jobs)
    df["image_path"] = [rel(p) for _, p, _ in jobs]
    df = df[ok].drop(columns=["url"]).reset_index(drop=True)
    df["format"] = "set"
    df["condition"] = "natural_coco"
    return df
