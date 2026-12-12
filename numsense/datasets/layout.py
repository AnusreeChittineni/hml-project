"""Is a set of object positions spatially grouped or scattered?

`gap_score` applies the rule that defines the synthetic `groups` arrangement: items are grouped when
the distance between clusters is clearly larger than the distance inside clusters. Single linkage
gives the merge distances; each cut that leaves >= 2 clusters, all with >= 2 items, is scored by
(next merge distance) / (last merge distance), i.e. smallest between-group gap / largest within-group
link. The score is the best cut. It is unit-free, so raw pixel positions can be used.
1.0 = no valid grouping at all (scattered).
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


def gap_score(xy: np.ndarray) -> tuple[float, int]:
    """Return (score >= 1, number of groups at the best cut; 1 when no valid cut exists)."""
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    if n < 4:
        return 1.0, 1
    Z = linkage(xy, "single")
    h = Z[:, 2]
    best, k_best = 1.0, 1
    for j in range(1, n - 1):  # j merges done -> n - j clusters
        if h[j] <= h[j - 1] or h[j - 1] <= 0:
            continue
        lab = fcluster(Z, n - j, criterion="maxclust")
        sizes = np.bincount(lab)[1:]
        if len(sizes) < 2 or sizes.min() < 2:
            continue
        s = h[j] / h[j - 1]
        if s > best:
            best, k_best = float(s), int(len(sizes))
    return best, k_best
