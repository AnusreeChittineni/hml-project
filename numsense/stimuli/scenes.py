"""Classroom-like scenes: a wall poster with a digit + a table with a set of objects.

Scene types
  congruent       poster digit == set count
  incongruent     poster digit != set count
  set_only        no poster
  symbol_only     poster, empty table
  multi_category  no poster; target category (count n) + distractor category (count m)

Each congruent/incongruent scene is also rendered as variants with the poster removed
("no_symbol") and with the set removed ("no_set"), all from the same random layout, for
masking attribution.
"""
from __future__ import annotations

import random

from PIL import Image, ImageDraw

from .primitives import ICON_COLORS, ICONS, PALETTE, available_fonts, draw_icon, get_font, place_items

SCENE_TYPES = ["congruent", "incongruent", "set_only", "symbol_only", "multi_category"]


def _layout(rng: random.Random, size: int):
    s = size / 224.0
    wall = tuple(rng.randint(200, 245) for _ in range(3))
    floor = (rng.randint(150, 190), rng.randint(110, 140), rng.randint(70, 100))
    poster_left = rng.random() < 0.5
    pw, ph = 74 * s, 84 * s
    px0 = (8 + rng.uniform(0, 10)) * s if poster_left else size - pw - (8 + rng.uniform(0, 10)) * s
    py0 = (8 + rng.uniform(0, 10)) * s
    poster = (px0, py0, px0 + pw, py0 + ph)
    # table occupies the other side, lower part
    tx0 = (poster[2] + 6 * s) if poster_left else 6 * s
    tx1 = (size - 6 * s) if poster_left else (poster[0] - 6 * s)
    table = (tx0, 70 * s, tx1, size - 8 * s)
    font = rng.choice(available_fonts() or [None])
    return dict(wall=wall, floor=floor, poster=poster, table=table, font=font, horizon=150 * s)


def render_scene(kind: str, set_n: int, sym_n: int | None, rng: random.Random, size: int = 224,
                 category: str | None = None, distractor: str | None = None, distractor_n: int = 0):
    """Return dict variant -> (image, meta). Variants: full (+ no_symbol, no_set for conflict types)."""
    s = size / 224.0
    L = _layout(rng, size)
    category = category or rng.choice(ICONS)
    show_poster = kind in ("congruent", "incongruent", "symbol_only")
    show_set = kind != "symbol_only"
    items = []
    if show_set:
        labels = [category] * set_n
        if kind == "multi_category":
            distractor = distractor or rng.choice([c for c in ICONS if c != category])
            labels += [distractor] * distractor_n
        rng.shuffle(labels)
        radii = [rng.uniform(9, 13) * s for _ in labels]
        tx0, ty0, tx1, ty1 = L["table"]
        pos = place_items(radii, rng, ("rect", tx0 + 3 * s, ty0 + 3 * s, tx1 - 3 * s, ty1 - 3 * s), margin=1.5)
        items = [(x, y, r, lab, PALETTE[rng.choice(ICON_COLORS[lab])], rng.uniform(0, 6.28))
                 for (x, y, r), lab in zip(pos, labels)]
    digit_color = tuple(rng.randint(0, 90) for _ in range(3))
    poster_bg = tuple(rng.randint(240, 255) for _ in range(3))

    def draw(with_poster: bool, with_set: bool):
        img = Image.new("RGB", (size, size), L["wall"])
        d = ImageDraw.Draw(img)
        d.rectangle([0, L["horizon"], size, size], fill=L["floor"])
        tx0, ty0, tx1, ty1 = L["table"]
        d.rectangle([tx0, ty0, tx1, ty1], fill=(225, 205, 170), outline=(120, 90, 60), width=max(1, int(2 * s)))
        if with_poster and sym_n is not None:
            x0, y0, x1, y1 = L["poster"]
            d.rectangle([x0, y0, x1, y1], fill=poster_bg, outline=(60, 60, 60), width=max(1, int(2 * s)))
            text = str(sym_n)
            font = get_font(L["font"], int(56 * s))
            bx0, by0, bx1, by1 = d.textbbox((0, 0), text, font=font)
            tw, th = bx1 - bx0, by1 - by0
            d.text(((x0 + x1 - tw) / 2 - bx0, (y0 + y1 - th) / 2 - by0), text, font=font, fill=digit_color)
        if with_set:
            for x, y, r, lab, col, ang in items:
                draw_icon(d, lab, x, y, r, col, angle=ang)
        return img

    meta = dict(
        scene_type=kind, set_number=set_n if show_set else None, symbol_number=sym_n if show_poster else None,
        distractor_number=distractor_n if kind == "multi_category" else 0, category=category,
        distractor_category=distractor if kind == "multi_category" else None,
        poster_bbox=list(map(float, L["poster"])) if show_poster else None,
        table_bbox=list(map(float, L["table"])),
    )
    out = {"full": (draw(show_poster, show_set), meta)}
    if kind in ("congruent", "incongruent"):
        out["no_symbol"] = (draw(False, True), meta)
        out["no_set"] = (draw(True, False), meta)
    return out
