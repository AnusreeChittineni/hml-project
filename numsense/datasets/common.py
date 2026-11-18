"""Helpers shared by the dataset loaders."""
from __future__ import annotations

import hashlib
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

UA = {"User-Agent": "numsense-research/0.1 (academic numerosity study)"}


def balance(df: pd.DataFrame, col: str, per_value: int | None, seed: int) -> pd.DataFrame:
    """Keep at most per_value rows for each value of col (random, reproducible)."""
    if not per_value or df.empty:
        return df
    # explicit loop: groupby.apply drops the grouping column in recent pandas
    keep = [g.sample(min(len(g), per_value), random_state=seed).index for _, g in df.groupby(col)]
    return df.loc[[i for idx in keep for i in idx]].reset_index(drop=True)


def save_image(img: Image.Image, path: Path, max_side: int | None = 640) -> None:
    img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=92)


def download_images(jobs: list[tuple[str, Path, str | None]], workers: int = 16, timeout: float = 15.0,
                    max_side: int | None = 640) -> list[bool]:
    """Download (url, dest, sha256-or-None) jobs in parallel. Returns success flags."""

    def one(job):
        url, dest, sha = job
        if dest.exists():
            return True
        try:
            for attempt in range(5):  # back off on rate limiting (Flickr returns 429)
                r = requests.get(url, headers=UA, timeout=timeout)
                if r.status_code != 429:
                    break
                time.sleep(2 ** attempt + random.random())
            r.raise_for_status()
            if sha and hashlib.sha256(r.content).hexdigest() != sha:
                return False  # image changed since the dataset was made: label no longer valid
            save_image(Image.open(io.BytesIO(r.content)), dest, max_side)
            return True
        except Exception:
            return False

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, jobs))


def download_file(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, headers=UA, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)
    return dest
