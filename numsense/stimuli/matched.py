"""Yoked, cue-jittered layouts for the core experiment.

Two requirements from the design:
  1. Cues vary apart from number. Every image draws an item size and a field size. Following DeWind
     et al. (2015), both are parameterised so that they are independent of the count:
        Size    = total area x item area      = N * a^2    -> a  proportional to N^-1/2
        Spacing = hull area^2 / N             = H^2 / N    -> H  proportional to N^+1/2
     so log Size and log Spacing can later be entered as covariates next to log N.
  2. Arrangements are matched. Draw i at count N ("yoke" i) fixes the item radius, convex hull,
     icon type and background, and is reused for random, groups (every group size) and grid.

What cannot be matched is nearest-neighbour distance: proximity is what defines a group.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .arrange import grid_shape, place_groups
from .cues import hull_area_and_corners
from .primitives import ICONS

N_REF = 30  # radius_ref / hull_ref in the config are the values at this count
_CIRC = np.array([(math.cos(t), math.sin(t)) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)])


def draw_yokes(n: int, k: int, seed: int, jitter: dict) -> list[dict]:
    """k appearance draws for count n. Size and field draws are stratified, so every count gets the
    same spread of log Size and log Spacing."""
    rng = random.Random(f"yoke/{seed}/{n}")

    def strat(lo, hi):
        u = [(j + rng.random()) / k for j in range(k)]
        rng.shuffle(u)
        return [math.exp(math.log(lo) + v * (math.log(hi) - math.log(lo))) for v in u]

    radii, hulls = strat(*jitter["radius_ref"]), strat(*jitter["hull_ref"])
    return [dict(yoke=i, radius=radii[i] * (N_REF / n) ** 0.25, hull=hulls[i] * (n / N_REF) ** 0.5,
                 category=rng.choice(ICONS), bg=tuple(rng.randint(235, 255) for _ in range(3)))
            for i in range(k)]


def layout_hull(placed) -> float:
    P = np.array([(x, y) for x, y, _ in placed])
    return hull_area_and_corners((P[:, None] + placed[0][2] * _CIRC[None]).reshape(-1, 2))[0]


def place_matched(n: int, r: float, hull: float, arrangement: str, rng: random.Random, size: int = 224,
                  group_size: int | None = None, tol: float = 0.05, margin: float = 3.0, tries: int = 4000,
                  max_aspect: float = 2.0):
    """Place n items of radius r so that their convex hull is within `tol` of `hull`.
    Counts below 4 have no usable hull; they only use the field radius implied by `hull`."""
    s = size / 224.0
    r, hull = r * s, hull * s * s
    R = math.sqrt(hull / math.pi) * 1.15
    for _ in range(tries):
        region = ("circle", 0.0, 0.0, R)
        meta = {"arrangement": arrangement}
        try:
            if arrangement == "random" or n == 1:
                placed = _scatter(n, r, rng, R)
                meta["arrangement"] = "random"
            elif arrangement == "groups":
                placed = place_groups(n, group_size, r, rng, region, intra_gap=0.15 * r + 2.5,
                                      inter_gap=1.2 * r + 6.0, restarts=1, tries=150)
                meta.update(group_size=group_size, n_groups=n // group_size)
            elif arrangement == "grid":
                rows, cols = grid_shape(n, max_aspect)
                # spacing d that gives the target hull: (a d)(b d) + 2 r (a + b) d + pi r^2 = hull
                a, b = rows - 1, cols - 1
                B = 2 * r * (a + b)
                d = (-B + math.sqrt(B * B - 4 * a * b * (math.pi * r * r - hull))) / (2 * a * b)
                placed = _lattice(rows, cols, d * rng.uniform(0.98, 1.02), r, rng)
                meta.update(grid_rows=rows, grid_cols=cols)
            else:
                raise KeyError(arrangement)
        except (ValueError, RuntimeError):
            R *= 1.03
            continue
        if n >= 4:
            got = layout_hull(placed)
            if abs(got / hull - 1) > tol:
                if arrangement != "grid":
                    R *= (hull / got) ** 0.2  # damped: single layouts are noisy
                continue
        # put the array at a random position that keeps every item inside the image
        xs, ys = [p[0] for p in placed], [p[1] for p in placed]
        lo, hi = margin + r, size - margin - r
        if max(xs) - min(xs) > hi - lo or max(ys) - min(ys) > hi - lo:
            if arrangement != "grid":
                R *= 0.99
            continue
        dx, dy = rng.uniform(lo - min(xs), hi - max(xs)), rng.uniform(lo - min(ys), hi - max(ys))
        return [(x + dx, y + dy, r) for x, y, _ in placed], meta
    raise ValueError(f"no {arrangement} layout for n={n} g={group_size} r={r:.1f} hull={hull:.0f}")


def _scatter(n, r, rng, R, margin=3.5, tries=300):
    """Uniform scatter in a disc, fixed radius (primitives.place_items shrinks items that do not fit)."""
    pts, dmin2 = [], (2 * r + margin) ** 2
    for _ in range(n):
        for _ in range(tries):
            rho, th = (R - r) * math.sqrt(rng.random()), rng.random() * 2 * math.pi
            x, y = rho * math.cos(th), rho * math.sin(th)
            if all((x - a) ** 2 + (y - b) ** 2 >= dmin2 for a, b, _ in pts):
                pts.append((x, y, r))
                break
        else:
            raise ValueError("too dense")
    return pts


def _lattice(rows, cols, d, r, rng, jitter=0.06):
    if d * (1 - 2 * jitter) < 2 * r + 3:
        raise ValueError("grid too dense")
    th = rng.uniform(0, 2 * math.pi)
    ct, st = math.cos(th), math.sin(th)
    out = []
    for i in range(rows):
        for j in range(cols):
            u = (j - (cols - 1) / 2 + rng.uniform(-jitter, jitter)) * d
            v = (i - (rows - 1) / 2 + rng.uniform(-jitter, jitter)) * d
            out.append((u * ct - v * st, u * st + v * ct, r))
    return out
