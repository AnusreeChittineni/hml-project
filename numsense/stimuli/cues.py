"""Non-numerical cue measurement (area, convex hull, density, item size, colour entropy)."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def hull_area_and_corners(points: np.ndarray) -> tuple[float, int]:
    """Convex hull area of 2-D points and number of points on the hull."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        return 0.0, len(pts)
    try:
        h = ConvexHull(pts)
        return float(h.volume), int(len(h.vertices))
    except QhullError:  # collinear
        return 0.0, len(pts)


def mask_cues(mask: np.ndarray, centers: list[tuple[float, float]], colors: list | None = None) -> dict:
    """Cues from a binary item mask (H, W) plus item centres."""
    n = len(centers)
    total_area = float(mask.sum())
    ys, xs = np.nonzero(mask)
    if len(xs) >= 3:
        field_area, _ = hull_area_and_corners(np.stack([xs, ys], 1)[:: max(1, len(xs) // 4000)])
    else:
        field_area = 0.0
    _, corners = hull_area_and_corners(np.array(centers)) if n else (0.0, 0)
    out = {
        "total_area": total_area,
        "hull_area": field_area,
        "density": n / field_area if field_area > 0 else np.nan,
        "mean_item_area": total_area / n if n else np.nan,
        "hull_corners": corners,
    }
    if colors is not None and n:
        cnt = Counter(colors)
        p = np.array(list(cnt.values()), dtype=float) / n
        out["color_entropy"] = float(-(p * np.log2(p)).sum())
    return out


def size_spacing(cues: dict, n: int) -> dict:
    """DeWind et al. (2015) axes from measured cues. Both are independent of number by construction:
    Size = total area x item area, Spacing = hull area x (hull area / n). Item size, total area and
    contour length are functions of (Size, n); density and hull of (Spacing, n)."""
    ta, fa = cues.get("total_area", 0) or 0, cues.get("hull_area", 0) or 0
    return {"log_size": math.log(ta * ta / n) if ta > 0 else np.nan,
            "log_spacing": math.log(fa * fa / n) if fa > 0 else np.nan}


def point_cues(points: np.ndarray, image_area: float = 1.0) -> dict:
    """Cues from point annotations (normalised coords) for natural datasets."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    area, corners = hull_area_and_corners(pts)
    area /= image_area
    return {
        "hull_area": area,
        "density": n / area if area > 0 else np.nan,
        "hull_corners": corners,
        "spread": float(np.sqrt(((pts - pts.mean(0)) ** 2).sum(1).mean())) if n else np.nan,
    }


def entropy_of(labels) -> float:
    cnt = Counter(labels)
    n = sum(cnt.values())
    return -sum(c / n * math.log2(c / n) for c in cnt.values()) if n else 0.0
