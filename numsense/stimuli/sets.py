"""Set stimuli.

Item types
  dots_area      black dots, equal total area across counts (any arrangement)
  clipart        coloured procedural icons (apples, blocks, ...), size depends only on N (any arrangement)
  dots           black dots whose size and layout come from matched.py (core experiment)
  dots_perim     equal total perimeter                 (random only; Upadhyay & Varma ladder)
  shapes_mixed   mixed shapes, fixed size              (random only)
  shapes_random  random shapes and sizes               (random only)

Arrangements (see arrange.py): random | groups (needs group_size) | grid | factorial (= groups)
"""
from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw

from .arrange import arrange
from .cues import mask_cues
from .primitives import ICON_COLORS, ICONS, PALETTE, SHAPES, draw_icon, draw_shape, place_items

STRUCTURED_ITEMS = ["dots_area", "clipart"]
SET_CONDITIONS = ["dots_area", "dots_perim", "shapes_mixed", "shapes_random", "clipart"]


def item_radius(item: str, n: int, size: int = 224) -> float:
    s = size / 224.0
    if item == "dots_area":
        return min(30.0 * s, math.sqrt(0.05 * size * size / (n * math.pi)))
    if item == "clipart":
        return s * min(16.0, 40.0 / math.sqrt(n))
    raise ValueError(item)


def _nn_dist(placed) -> float:
    if len(placed) < 2:
        return float("nan")
    P = np.array([(x, y) for x, y, _ in placed])
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    return float(D.min(1).mean())


def render_set(item: str, n: int, rng: random.Random, size: int = 224, category: str | None = None,
               arrangement: str = "random", group_size: int | None = None, layout=None, bg=None):
    """Return (PIL image, metadata dict) for n items. Raises ValueError if the layout is infeasible.
    `layout` = (placed, meta) from matched.place_matched overrides item size and placement."""
    s = size / 224.0
    field = ("circle", size / 2, size / 2, 100 * s)
    bg_fixed, bg = bg, (255, 255, 255)
    colors = ["black"] * n
    arr_meta = {"arrangement": "random"}

    if item == "dots" and layout is None:
        raise ValueError("item 'dots' needs stimuli.jitter (see matched.py); use dots_area otherwise")
    if layout is not None and item not in ("dots", "clipart"):
        raise ValueError(f"{item} does not support matched layouts")
    if item == "dots" or item in STRUCTURED_ITEMS:
        if layout is not None:
            placed, arr_meta = layout
        else:
            placed, arr_meta = arrange(n, item_radius(item, n, size), arrangement, rng, field, group_size)
        if item.startswith("dots"):
            kinds = ["circle"] * n
        else:
            category = category or rng.choice(ICONS)
            kinds = [category] * n
            colors = [rng.choice(ICON_COLORS[category]) for _ in range(n)]
            bg = bg_fixed or tuple(rng.randint(235, 255) for _ in range(3))
    else:
        if arrangement != "random":
            raise ValueError(f"{item} supports only random arrangement")
        if item == "dots_perim":
            radii = [max(3.0 * s, 30 * s / n)] * n
            kinds = ["circle"] * n
        elif item == "shapes_mixed":
            radii = [13 * s] * n
            kinds = [rng.choice(SHAPES) for _ in range(n)]
        elif item == "shapes_random":
            radii = [rng.uniform(6, 20) * s for _ in range(n)]
            kinds = [rng.choice(SHAPES) for _ in range(n)]
        else:
            raise ValueError(item)
        placed = place_items(radii, rng, field)

    angles = [rng.random() * 2 * math.pi for _ in range(n)]
    img = Image.new("RGB", (size, size), bg)
    mask = Image.new("L", (size, size), 0)
    d, md = ImageDraw.Draw(img), ImageDraw.Draw(mask)
    for (x, y, r), k, c, a in zip(placed, kinds, colors, angles):
        rgb = (0, 0, 0) if c == "black" else PALETTE[c]
        if k in SHAPES:
            draw_shape(d, k, x, y, r, rgb, a)
            draw_shape(md, k, x, y, r, 255, a)
        else:
            draw_icon(d, k, x, y, r, rgb, angle=a)
            draw_icon(md, k, x, y, r, rgb, mono=255, angle=a)
    meta = mask_cues(np.array(mask) > 0, [(x, y) for x, y, _ in placed], colors)
    meta["total_perimeter"] = float(sum(2 * math.pi * r for _, _, r in placed))
    meta["nn_dist"] = _nn_dist(placed)
    meta["item_radius"] = float(np.mean([r for _, _, r in placed]))
    meta["category"] = category if item == "clipart" else ("dots" if item.startswith("dots") else "shapes")
    meta.update(arr_meta)
    return img, meta
