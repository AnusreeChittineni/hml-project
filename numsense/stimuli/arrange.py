"""Spatial arrangements of N equal-size items: random scatter, groups of g, r x c grid.

Item radius is fixed by the caller (it depends on N and item type, never on arrangement), so
total item area is matched across arrangements at the same count. Hull, density and spacing
are not matched; they are measured and handled statistically.
"""
from __future__ import annotations

import math
import random

from .primitives import place_items


def grid_shape(n: int, max_aspect: float = 3.0) -> tuple[int, int] | None:
    """Most square r x c (r <= c, r >= 2) with r*c == n, or None (primes, too elongated)."""
    best = None
    for r in range(2, int(math.isqrt(n)) + 1):
        if n % r == 0:
            best = (r, n // r)
    if best is None or best[1] / best[0] > max_aspect:
        return None
    return best


def valid_group_sizes(n: int, sizes) -> list[int]:
    """Group sizes g that split n into >= 2 groups of >= 2 items."""
    return [g for g in sizes if g >= 2 and n % g == 0 and n // g >= 2]


def _ring(g: int, r: float, gap: float, rng: random.Random, jitter: float = 0.06):
    """Compact canonical cluster: g items on a ring (pair, triangle, square, pentagon, hexagon)."""
    step = 2 * r + gap
    rho = step / 2 if g == 2 else step / (2 * math.sin(math.pi / g))
    a0 = rng.random() * 2 * math.pi
    return [(rho * math.cos(a0 + 2 * math.pi * i / g) + rng.uniform(-jitter, jitter) * r,
             rho * math.sin(a0 + 2 * math.pi * i / g) + rng.uniform(-jitter, jitter) * r) for i in range(g)]


def _inside(x, y, r, region):
    _, cx, cy, R = region
    return (x - cx) ** 2 + (y - cy) ** 2 <= (R - r) ** 2


def place_groups(n: int, g: int, r: float, rng: random.Random, region, intra_gap=None, inter_gap=None,
                 restarts=80, tries=400):
    """n // g clusters of g items. Items in a cluster are spaced intra_gap apart; items of
    different clusters are at least inter_gap apart (~3-4x larger), so groups are visible."""
    k = n // g
    # gaps leave >= 2 px of background after jitter and PIL's +1 px ellipse rasterisation
    intra_gap = 0.35 * r + 3.0 if intra_gap is None else intra_gap
    inter_gap = 1.0 * r + 6.0 if inter_gap is None else inter_gap
    _, cx0, cy0, R = region
    for _ in range(restarts):
        pts = []
        ok = True
        for _ in range(k):
            for _ in range(tries):
                rho = R * math.sqrt(rng.random())
                th = rng.random() * 2 * math.pi
                cx, cy = cx0 + rho * math.cos(th), cy0 + rho * math.sin(th)
                cand = [(cx + dx, cy + dy) for dx, dy in _ring(g, r, intra_gap, rng)]
                if not all(_inside(x, y, r, region) for x, y in cand):
                    continue
                if all((x - px) ** 2 + (y - py) ** 2 >= (2 * r + inter_gap) ** 2 for x, y in cand for px, py in pts):
                    pts.extend(cand)
                    break
            else:
                ok = False
                break
        if ok:
            return [(x, y, r) for x, y in pts]
    raise ValueError(f"cannot place {k} groups of {g} (r={r:.1f})")


def place_grid(n: int, r: float, rng: random.Random, region, span=(0.6, 0.9), jitter: float = 0.06):
    """Regular r x c lattice with random spacing, rotation and position, so a count is not one
    fixed template (otherwise counts could be told apart by the layout's outline alone)."""
    shape = grid_shape(n)
    if shape is None:
        raise ValueError(f"no grid for n={n}")
    rows, cols = shape
    if rng.random() < 0.5:
        rows, cols = cols, rows
    _, cx, cy, R = region
    half_diag = 0.5 * math.hypot(cols - 1, rows - 1)            # in units of spacing d
    d_fit = (R - r - 2) / (half_diag * (1 + jitter)) if half_diag else 2 * R
    d_min = (2 * r + 4) / (1 - 2 * jitter)
    d = min(rng.uniform(*span) * 2 * R / max(rows, cols), d_fit)
    if d < d_min:
        raise ValueError(f"grid {rows}x{cols} too dense for r={r:.1f}")
    th = rng.uniform(0, 2 * math.pi)
    ct, st = math.cos(th), math.sin(th)
    slack = max(0.0, R - r - 2 - d * half_diag * (1 + jitter))  # room left to shift the whole grid
    sx, sy = rng.uniform(-slack, slack) * 0.7, rng.uniform(-slack, slack) * 0.7
    pts = []
    for i in range(rows):
        for j in range(cols):
            u = (j - (cols - 1) / 2 + rng.uniform(-jitter, jitter)) * d
            v = (i - (rows - 1) / 2 + rng.uniform(-jitter, jitter)) * d
            pts.append((cx + sx + u * ct - v * st, cy + sy + u * st + v * ct, r))
    return pts, rows, cols


def arrange(n: int, r: float, arrangement: str, rng: random.Random, region, group_size: int | None = None):
    """Return (positions [(x, y, r)], meta)."""
    if arrangement == "random" or n == 1:
        return place_items([r] * n, rng, region), {"arrangement": "random"}
    if arrangement in ("groups", "factorial"):
        if not group_size or n % group_size or n // group_size < 2:
            raise ValueError(f"bad group size {group_size} for n={n}")
        return place_groups(n, group_size, r, rng, region), {
            "arrangement": arrangement, "group_size": group_size, "n_groups": n // group_size}
    if arrangement == "grid":
        pts, rows, cols = place_grid(n, r, rng, region)
        return pts, {"arrangement": "grid", "grid_rows": rows, "grid_cols": cols,
                     "group_size": cols, "n_groups": rows}
    raise ValueError(arrangement)
