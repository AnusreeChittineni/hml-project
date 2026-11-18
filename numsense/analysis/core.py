"""Similarity effects and the mental number line (Upadhyay & Varma 2023; Shah et al. 2023).

Linking hypothesis: the more similar the representations of two numerosities, the harder
(slower) they are to discriminate. Human signatures:
  distance effect  similarity falls as |a - b| grows                (distance_rho < 0)
  size effect      at a fixed distance, larger pairs are more similar (size_slope > 0)
  ratio effect     similarity rises as min/max approaches 1         (ratio_rho > 0)
and a 1-D MDS of the similarity matrix gives a log-compressed number line.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress, pearsonr, spearmanr


def means_by_number(X: np.ndarray, nums: np.ndarray, min_per: int = 1):
    ns = np.array([n for n in np.unique(nums) if (nums == n).sum() >= min_per])
    if len(ns) == 0:
        return ns, np.zeros((0, X.shape[1]))
    return ns, np.stack([X[nums == n].mean(0) for n in ns])


def cosine(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    B = A if B is None else B
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return An @ Bn.T


def _safe_rho(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def similarity_effects(S: np.ndarray, ns: np.ndarray) -> dict:
    ns = np.asarray(ns, dtype=float)
    i, j = np.triu_indices(len(ns), 1)
    a, b, s = ns[i], ns[j], S[i, j]
    out = {"n_numbers": len(ns), "mean_sim": float(s.mean()) if len(s) else np.nan}
    if len(s) < 3:
        return out
    dist = np.abs(a - b)
    lr = linregress(dist, s)
    out.update(distance_slope=lr.slope, distance_r2=lr.rvalue ** 2, distance_rho=_safe_rho(dist, s))
    # size effect: pairs at the smallest available distance, similarity vs magnitude
    adj = dist == dist.min()
    if adj.sum() >= 3:
        lr = linregress((a[adj] + b[adj]) / 2, s[adj])
        out.update(size_slope=lr.slope, size_r2=lr.rvalue ** 2, size_rho=_safe_rho((a[adj] + b[adj]) / 2, s[adj]))
    # partial size effect over all pairs: s ~ distance + mean magnitude (standardised beta)
    Z = np.column_stack([np.ones_like(s), (dist - dist.mean()) / (dist.std() + 1e-12),
                         ((a + b) / 2 - ((a + b) / 2).mean()) / (((a + b) / 2).std() + 1e-12)])
    beta, *_ = np.linalg.lstsq(Z, (s - s.mean()) / (s.std() + 1e-12), rcond=None)
    out["size_beta_partial"] = float(beta[2])
    # ratio effect: exponential fit s = c0 + c1 * exp(c2 * r)
    r = np.minimum(a, b) / np.maximum(a, b)
    out["ratio_rho"] = _safe_rho(r, s)
    try:
        f = lambda x, c0, c1, c2: c0 + c1 * np.exp(c2 * x)
        p, _ = curve_fit(f, r, s, p0=(s.min(), 0.01 * (s.max() - s.min() + 1e-6), 3.0), maxfev=20000)
        pred = f(r, *p)
        out["ratio_r2"] = float(1 - ((s - pred) ** 2).sum() / (((s - s.mean()) ** 2).sum() + 1e-12))
    except Exception:
        out["ratio_r2"] = linregress(r, s).rvalue ** 2
    return out


def classical_mds_1d(S: np.ndarray) -> np.ndarray:
    D = np.clip(1 - S, 0, None)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    n = len(D)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh(B)
    return V[:, -1] * np.sqrt(max(w[-1], 0))


def number_line(S: np.ndarray, ns: np.ndarray) -> dict:
    ns = np.asarray(ns, dtype=float)
    if len(ns) < 3:
        return {}
    x = classical_mds_1d(S)
    if _safe_rho(x, ns) < 0:
        x = -x
    out = {"mnl_rho": _safe_rho(x, ns)}
    if np.std(x) > 0:
        r_lin = pearsonr(x, ns).statistic
        r_log = pearsonr(x, np.log(ns)).statistic
        out.update(mnl_r_linear=r_lin, mnl_r_log=r_log, mnl_compression=r_log - r_lin)
    rank_x, rank_n = np.argsort(np.argsort(x)), np.argsort(np.argsort(ns))
    out["mnl_out_of_place"] = ",".join(str(int(n)) for n, rx, rn in zip(ns, rank_x, rank_n) if rx != rn)
    xn = (x - x.min()) / (x.max() - x.min() + 1e-12)
    out["mnl_coords"] = ";".join(f"{int(n)}:{v:.3f}" for n, v in zip(ns, xn))
    return out
