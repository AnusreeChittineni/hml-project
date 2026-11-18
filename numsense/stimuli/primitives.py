"""Drawing primitives: geometric shapes, procedural clip-art icons, non-overlapping placement.

Every item fits inside a circle of radius r around (cx, cy), so placement only needs radii.
Each draw function takes `mono`: when set, every part is filled with that value, which is
used to draw the item into a binary mask for measuring non-numerical cues.
"""
from __future__ import annotations

import math
import random

from PIL import ImageDraw, ImageFont

SHAPES = ["circle", "square", "triangle", "star", "diamond"]
ICONS = ["apples", "blocks", "balls", "flowers", "stars", "people"]

PALETTE = {
    "red": (214, 39, 40), "green": (44, 160, 44), "blue": (31, 119, 180),
    "orange": (255, 127, 14), "purple": (148, 103, 189), "yellow": (240, 200, 20),
    "pink": (227, 119, 194), "teal": (23, 190, 207),
}
ICON_COLORS = {
    "apples": ["red", "green", "yellow"],
    "blocks": ["red", "blue", "green", "yellow", "orange", "purple"],
    "balls": ["red", "blue", "orange", "purple", "teal"],
    "flowers": ["pink", "purple", "yellow", "orange"],
    "stars": ["yellow", "orange"],
    "people": ["blue", "red", "green", "purple", "orange"],
}


def _poly(cx, cy, r, k, angle=0.0):
    return [(cx + r * math.cos(angle + 2 * math.pi * i / k),
             cy + r * math.sin(angle + 2 * math.pi * i / k)) for i in range(k)]


def _star(cx, cy, r, angle=0.0, inner=0.45, k=5):
    pts = []
    for i in range(2 * k):
        rr = r if i % 2 == 0 else r * inner
        a = angle - math.pi / 2 + math.pi * i / k
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def _darker(c, f=0.6):
    return tuple(int(v * f) for v in c)


def _lighter(c, f=0.5):
    return tuple(int(v + (255 - v) * f) for v in c)


def draw_shape(draw: ImageDraw.ImageDraw, kind: str, cx, cy, r, fill, angle=0.0):
    if kind == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif kind == "square":
        draw.polygon(_poly(cx, cy, r, 4, angle + math.pi / 4), fill=fill)
    elif kind == "triangle":
        draw.polygon(_poly(cx, cy, r, 3, angle - math.pi / 2), fill=fill)
    elif kind == "diamond":
        draw.polygon(_poly(cx, cy, r, 4, angle), fill=fill)
    elif kind == "star":
        draw.polygon(_star(cx, cy, r, angle), fill=fill)
    else:
        raise ValueError(kind)


def draw_icon(draw: ImageDraw.ImageDraw, kind: str, cx, cy, r, color, mono=None, angle=0.0):
    """Procedural clip-art icon inside radius r. `color` is an RGB tuple."""
    c = color
    f = (lambda x: mono) if mono is not None else (lambda x: x)
    if kind == "apples":
        br = 0.8 * r
        draw.ellipse([cx - br, cy - br + 0.15 * r, cx + br, cy + br + 0.15 * r], fill=f(c))
        draw.rectangle([cx - 0.07 * r, cy - 0.95 * r, cx + 0.07 * r, cy - 0.5 * r], fill=f((110, 70, 30)))
        draw.ellipse([cx + 0.05 * r, cy - 0.95 * r, cx + 0.55 * r, cy - 0.6 * r], fill=f((40, 150, 40)))
    elif kind == "blocks":
        s = 0.7 * r
        draw.polygon(_poly(cx, cy, r * 0.98, 4, angle + math.pi / 4), fill=f(_darker(c)))
        draw.polygon(_poly(cx, cy, r * 0.78, 4, angle + math.pi / 4), fill=f(c))
        draw.polygon(_poly(cx, cy, s * 0.5, 4, angle + math.pi / 4), fill=f(_lighter(c)))
    elif kind == "balls":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=f(c))
        draw.ellipse([cx - r, cy - 0.22 * r, cx + r, cy + 0.22 * r], fill=f((245, 245, 245)))
    elif kind == "flowers":
        for i in range(5):
            a = angle + 2 * math.pi * i / 5
            px, py = cx + 0.55 * r * math.cos(a), cy + 0.55 * r * math.sin(a)
            draw.ellipse([px - 0.42 * r, py - 0.42 * r, px + 0.42 * r, py + 0.42 * r], fill=f(c))
        draw.ellipse([cx - 0.3 * r, cy - 0.3 * r, cx + 0.3 * r, cy + 0.3 * r], fill=f((250, 210, 40)))
    elif kind == "stars":
        draw.polygon(_star(cx, cy, r, angle), fill=f(c))
    elif kind == "people":
        draw.ellipse([cx - 0.3 * r, cy - 0.95 * r, cx + 0.3 * r, cy - 0.35 * r], fill=f((230, 190, 150)))
        draw.polygon([(cx - 0.25 * r, cy - 0.3 * r), (cx + 0.25 * r, cy - 0.3 * r),
                      (cx + 0.6 * r, cy + 0.85 * r), (cx - 0.6 * r, cy + 0.85 * r)], fill=f(c))
    else:
        raise ValueError(kind)


def place_items(radii, rng: random.Random, region, margin=3.5, tries_per_item=3000, restarts=40):
    """Rejection-sample non-overlapping centres for items of the given radii.

    region: ("circle", cx, cy, R) or ("rect", x0, y0, x1, y1). Items lie fully inside it.
    Returns a list of (x, y, r) in the input order. If placement keeps failing, radii shrink
    by 10% per round; the realised radii are returned so cue measurement stays exact.
    """
    scale = 1.0
    order = sorted(range(len(radii)), key=lambda i: -radii[i])
    for _ in range(8):
        rs = [r * scale for r in radii]
        for _ in range(restarts):
            placed = {}
            ok = True
            for i in order:
                r = rs[i]
                for _ in range(tries_per_item):
                    if region[0] == "circle":
                        _, cx, cy, R = region
                        if R - r <= 0:
                            break
                        rho = (R - r) * math.sqrt(rng.random())
                        th = rng.random() * 2 * math.pi
                        x, y = cx + rho * math.cos(th), cy + rho * math.sin(th)
                    else:
                        _, x0, y0, x1, y1 = region
                        if x1 - x0 <= 2 * r or y1 - y0 <= 2 * r:
                            break
                        x, y = rng.uniform(x0 + r, x1 - r), rng.uniform(y0 + r, y1 - r)
                    if all((x - px) ** 2 + (y - py) ** 2 >= (r + pr + margin) ** 2
                           for (px, py, pr) in placed.values()):
                        placed[i] = (x, y, r)
                        break
                else:
                    ok = False
                if not ok or i not in placed:
                    ok = False
                    break
            if ok:
                return [placed[i] for i in range(len(radii))]
        scale *= 0.9
    raise RuntimeError(f"could not place {len(radii)} items in {region}")


# ---------------------------------------------------------------- fonts
_FONT_CANDIDATES = [
    "arial.ttf", "arialbd.ttf", "times.ttf", "timesbd.ttf", "cour.ttf", "courbd.ttf",
    "georgia.ttf", "verdana.ttf", "calibri.ttf", "comic.ttf", "segoeui.ttf", "tahoma.ttf",
    "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSerif.ttf", "DejaVuSansMono.ttf",
    "LiberationSans-Regular.ttf", "LiberationSerif-Regular.ttf",
    "Arial.ttf", "Helvetica.ttc", "Times New Roman.ttf", "Courier New.ttf",
]
_FONTS: list[str] | None = None


def available_fonts() -> list[str]:
    global _FONTS
    if _FONTS is None:
        _FONTS = []
        for name in _FONT_CANDIDATES:
            try:
                ImageFont.truetype(name, 20)
                _FONTS.append(name)
            except OSError:
                continue
    return _FONTS


def get_font(name: str | None, size: int):
    if name is not None:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)
