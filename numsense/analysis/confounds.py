"""Is it number, or area / spread / density? Partial RSA (Karami et al. 2025; Testolin et al. 2020).

Image-level model RDM (cosine distance) is correlated with predictor RDMs |log x_i - log x_j|
for number and each non-numerical cue. Partial Spearman: rank-transform, regress out the
other predictors, correlate residuals. Cues with no variance in a unit (e.g. total area in
the area-controlled dots) are dropped automatically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

CUES = ["number", "total_area", "hull_area", "density", "mean_item_area", "nn_dist"]


def partial_rsa(X: np.ndarray, meta: pd.DataFrame, max_n: int = 400, seed: int = 0, cues=CUES) -> dict:
    cols = [c for c in cues if c in meta.columns and meta[c].notna().mean() > 0.9]
    if "number" not in cols:
        return {}
    keep = meta[cols].notna().all(1).to_numpy()
    X, meta = X[keep], meta[keep]
    if len(X) > max_n:
        idx = np.random.default_rng(seed).choice(len(X), max_n, replace=False)
        X, meta = X[idx], meta.iloc[idx]
    if len(X) < 20:
        return {}
    y = rankdata(pdist(X.astype(np.float64), "cosine"))
    preds = {}
    for c in cols:
        v = np.log(meta[c].to_numpy(dtype=float) + 1e-6)
        d = pdist(v[:, None], "cityblock")
        if d.std() > 1e-9:
            preds[c] = rankdata(d)
    if "number" not in preds:
        return {}
    out = {"n_images": len(X), "cues_used": ",".join(preds)}
    names = list(preds)
    P = np.column_stack([preds[c] for c in names])
    for k, c in enumerate(names):
        out[f"rho_{c}"] = float(np.corrcoef(y, P[:, k])[0, 1])
        others = np.delete(P, k, axis=1)
        Z = np.column_stack([np.ones(len(y)), others])
        ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        rp = P[:, k] - Z @ np.linalg.lstsq(Z, P[:, k], rcond=None)[0]
        out[f"partial_{c}"] = float(np.corrcoef(ry, rp)[0, 1]) if rp.std() > 1e-9 else np.nan
    return out
