"""Behaviour: how well can number be read out, and how noisy is the readout?

Cross-validated linear probe on log(n) (log because ANS noise is scalar).
  probe_r2       R^2 of log(n)
  exact_acc      round(pred) == n                      (Zhao et al. 2025)
  mae            |round(pred) - n|
  tol2_acc       |round(pred) - n| <= 2                (Zhao et al. 2025)
  weber_w        mean over n of SD(log pred | n): with scalar variability this estimates
                 the Weber fraction w (Halberda & Odic 2015)
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_probe(n_samples: int, dim: int, pca: int = 0):
    """Standardise -> (optional PCA) -> RidgeCV. PCA is off by default: keeping only the
    top-variance components can discard a low-variance number axis."""
    ridge = RidgeCV(alphas=np.logspace(-2, 5, 15))
    if not pca:
        return make_pipeline(StandardScaler(), ridge)
    k = max(2, min(pca, dim, n_samples - 2))
    return make_pipeline(StandardScaler(), PCA(n_components=k, random_state=0), ridge)


def count_metrics(pred_log: np.ndarray, n: np.ndarray) -> dict:
    y = np.log(n)
    pn = np.clip(np.rint(np.exp(pred_log)), 0, None)
    sds = [pred_log[n == k].std() for k in np.unique(n) if (n == k).sum() >= 3]
    return dict(
        probe_r2=float(1 - ((y - pred_log) ** 2).sum() / (((y - y.mean()) ** 2).sum() + 1e-12)),
        exact_acc=float((pn == n).mean()),
        mae=float(np.abs(pn - n).mean()),
        tol2_acc=float((np.abs(pn - n) <= 2).mean()),
        weber_w=float(np.mean(sds)) if sds else np.nan,
    )


def probe_unit(X: np.ndarray, n: np.ndarray, folds: int = 5, pca: int = 0, seed: int = 0) -> dict:
    if len(X) < folds * 4 or len(np.unique(n)) < 3:
        return {}
    pipe = make_probe(int(len(X) * (folds - 1) / folds), X.shape[1], pca)
    pred = cross_val_predict(pipe, X.astype(np.float64), np.log(n), cv=KFold(folds, shuffle=True, random_state=seed))
    return {"n_images": len(X), **count_metrics(pred, n)}


def fit_probe(X: np.ndarray, n: np.ndarray, pca: int = 0):
    return make_probe(len(X), X.shape[1], pca).fit(X.astype(np.float64), np.log(n))
