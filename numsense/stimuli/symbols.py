"""Symbol stimuli: digits ("7") and number words ("seven") in varied fonts, sizes, colours, tilt."""
from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw

from ..config import number_word
from .primitives import available_fonts, get_font


def render_text(text: str, rng: random.Random, size: int = 224, max_frac: float = 0.8,
                font_px: tuple[int, int] = (60, 130), bg=None, color=None, tilt: float = 15.0):
    fonts = available_fonts() or [None]
    font_name = rng.choice(fonts)
    px = rng.randint(*font_px)
    font = get_font(font_name, px)
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=font)
    w, h = x1 - x0, y1 - y0
    if w > max_frac * size:  # shrink long words to fit
        px = max(10, int(px * max_frac * size / w))
        font = get_font(font_name, px)
        x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=font)
        w, h = x1 - x0, y1 - y0
    layer = Image.new("L", (w + 8, h + 8), 0)
    ImageDraw.Draw(layer).text((4 - x0, 4 - y0), text, font=font, fill=255)
    layer = layer.rotate(rng.uniform(-tilt, tilt), expand=True, resample=Image.BICUBIC)
    bg = bg or tuple(rng.randint(235, 255) for _ in range(3))
    color = color or tuple(rng.randint(0, 90) for _ in range(3))
    img = Image.new("RGB", (size, size), bg)
    lw, lh = layer.size
    jx = rng.randint(0, max(0, size - lw)) if lw < size else 0
    jy = rng.randint(0, max(0, size - lh)) if lh < size else 0
    # bias toward the centre: average with centred position
    cx, cy = (size - lw) // 2, (size - lh) // 2
    pos = ((jx + cx) // 2, (jy + cy) // 2)
    img.paste(Image.new("RGB", layer.size, color), pos, layer)
    ink = float((np.array(layer) > 127).sum())
    return img, {"font": font_name or "default", "font_px": px, "total_area": ink}


def render_symbol(fmt: str, n: int, rng: random.Random, size: int = 224):
    if fmt == "digit":
        return render_text(str(n), rng, size)
    if fmt == "word":
        return render_text(number_word(n), rng, size, font_px=(36, 80))
    raise ValueError(fmt)
