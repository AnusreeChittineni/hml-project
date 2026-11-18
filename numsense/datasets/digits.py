"""Natural digit images: MNIST (handwritten) and SVHN (photographed house numbers).

These are the "symbol" counterpart to the natural set datasets: same numbers 1-9, real
appearance variation. SVHN crops can contain neighbouring digits; the label is the centre one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from ..config import rel


def _export(images, labels, root, cond, numbers, per_number, seed, prep):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    rows = []
    for n in numbers:
        if not 0 <= n <= 9:
            continue
        idx = np.flatnonzero(labels == n)
        idx = rng.choice(idx, size=min(per_number, len(idx)), replace=False)
        for j in idx:
            p = root / "images" / f"n{n}_{j:06d}.png"
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                prep(images[j]).save(p)
            rows.append(dict(image_path=rel(p), format="digit", condition=cond, number=int(n), category="symbol"))
    return pd.DataFrame(rows)


def load_mnist(dcfg, root, numbers, seed):
    from torchvision.datasets import MNIST

    ds = MNIST(root=str(root / "raw"), train=False, download=True)

    def prep(arr):
        img = Image.fromarray(np.asarray(arr), "L")
        img = ImageOps.invert(img)  # dark ink on light paper, like the rendered digits
        img = ImageOps.expand(img, border=6, fill=255)
        return img.resize((224, 224), Image.BICUBIC).convert("RGB")

    return _export(ds.data.numpy(), ds.targets.numpy(), root, "handwritten_mnist", numbers,
                   dcfg.get("per_number", 100), seed, prep)


def load_svhn(dcfg, root, numbers, seed):
    from torchvision.datasets import SVHN

    ds = SVHN(root=str(root / "raw"), split=dcfg.get("split", "test"), download=True)

    def prep(arr):  # (3, 32, 32) uint8
        return Image.fromarray(np.transpose(arr, (1, 2, 0))).resize((224, 224), Image.BICUBIC)

    return _export(ds.data, ds.labels, root, "natural_svhn", numbers, dcfg.get("per_number", 100), seed, prep)
