"""Scene analyses: which number does a cluttered scene's representation carry?

conflict (incongruent scenes, poster digit != set count)
  set-probe (trained on clean clip-art sets) and digit-probe (trained on clean digits) are
  applied to the scenes; Spearman of their output with the set count vs the poster digit.
masking
  cosine distance between the full scene and the scene with the poster removed (d_symbol)
  or the set removed (d_set); symbol_share = d_symbol / (d_symbol + d_set).
multi_category
  set-probe output vs target count, distractor count and total count.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .probes import fit_probe


def _rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 5 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def _cosdist(A, B):
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return 1 - (A * B).sum(1)


def scene_analysis(X: np.ndarray, man: pd.DataFrame, train_units: dict, pca: int = 128) -> list[dict]:
    """X: (N, D) one layer, row-aligned with man. train_units: {'set': unit, 'digit': unit}."""
    rows = []
    sc = man["format"] == "scene"
    if not sc.any():
        return rows
    full = sc & (man["variant"] == "full")
    probes = {}
    for kind, unit in train_units.items():
        m = (man["unit"] == unit).to_numpy()
        if m.sum() >= 20:
            probes[kind] = fit_probe(X[m], man.loc[m, "number"].to_numpy(), pca)

    for cond in ["incongruent", "congruent", "set_only", "symbol_only", "multi_category"]:
        m = (full & (man["condition"] == cond)).to_numpy()
        if m.sum() < 5:
            continue
        sub = man[m]
        for kind, pr in probes.items():
            pred = np.exp(pr.predict(X[m].astype(np.float64)))
            r = dict(analysis="probe_transfer", condition=cond, probe=kind, n_scenes=int(m.sum()),
                     rho_set=_rho(pred, sub["set_number"]), rho_symbol=_rho(pred, sub["symbol_number"]),
                     mean_pred=float(pred.mean()))
            if cond == "multi_category":
                r.update(rho_target=_rho(pred, sub["set_number"]),
                         rho_distractor=_rho(pred, sub["distractor_number"]),
                         rho_total=_rho(pred, sub["set_number"] + sub["distractor_number"]))
            rows.append(r)

    # masking attribution
    for cond in ["congruent", "incongruent"]:
        c = man[sc & (man["condition"] == cond)]
        if c.empty:
            continue
        piv = c.reset_index().pivot_table(index="scene_id", columns="variant", values="index", aggfunc="first").dropna()
        if piv.empty or not {"full", "no_symbol", "no_set"} <= set(piv.columns):
            continue
        f, ns_, nset = (piv[v].astype(int).to_numpy() for v in ("full", "no_symbol", "no_set"))
        d_sym, d_set = _cosdist(X[f], X[ns_]), _cosdist(X[f], X[nset])
        rows.append(dict(analysis="masking", condition=cond, n_scenes=len(piv),
                         d_symbol=float(d_sym.mean()), d_set=float(d_set.mean()),
                         symbol_share=float(np.mean(d_sym / (d_sym + d_set + 1e-12)))))
    return rows


def zeroshot_scenes(zs: np.ndarray, man: pd.DataFrame) -> list[dict]:
    rows = []
    for cond in ["incongruent", "congruent", "set_only", "symbol_only", "multi_category"]:
        m = ((man["format"] == "scene") & (man["variant"] == "full") & (man["condition"] == cond)).to_numpy()
        if m.sum() == 0:
            continue
        sub, p = man[m], zs[m]
        rows.append(dict(condition=cond, n=int(m.sum()),
                         says_set=float((p == sub["set_number"].to_numpy()).mean()),
                         says_symbol=float((p == sub["symbol_number"].to_numpy()).mean()),
                         says_total=float((p == (sub["set_number"] + sub["distractor_number"]).to_numpy()).mean())))
    return rows
