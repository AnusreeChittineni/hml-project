"""Does structure (groups, grids) change machine number representations?

weber_by_arrangement   precision: pairwise discrimination of nearby counts -> model Weber fraction w
                       (Halberda & Odic: P = Phi(|n1-n2| / (w * sqrt(n1^2 + n2^2))))
transfer_bias          bias: a log-count readout trained on random arrays, applied to grouped/grid
                       arrays at the same counts
unit_tuning            units: total vs group size on the factorial set (two-way ANOVA per unit,
                       population decoding, cross-group-size transfer)
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.special import erf
from scipy.stats import f as f_dist
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .probes import fit_probe, make_probe


def matched_counts(df: pd.DataFrame, arrangements, min_per: int) -> np.ndarray:
    """Counts present (with >= min_per images) in every arrangement."""
    sets = []
    for a in arrangements:
        vc = df.loc[df["arrangement"] == a, "number"].value_counts()
        sets.append(set(vc[vc >= min_per].index))
    return np.array(sorted(set.intersection(*sets))) if sets else np.array([])


def _phi(x):
    return 0.5 * (1 + erf(x / np.sqrt(2)))


def fit_weber(n1, n2, acc) -> float:
    """Least-squares w for P(correct) = Phi(|n1-n2| / (w sqrt(n1^2+n2^2))), chance = 0.5."""
    n1, n2, acc = map(np.asarray, (n1, n2, acc))
    grid = np.exp(np.linspace(np.log(0.01), np.log(5), 400))
    z = np.abs(n1 - n2) / np.sqrt(n1 ** 2 + n2 ** 2)
    sse = [((_phi(z / w) - acc) ** 2).sum() for w in grid]
    return float(grid[int(np.argmin(sse))])


def _pair_acc(Xa, Xb, folds, seed):
    X = np.vstack([Xa, Xb]).astype(np.float64)
    y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    k = int(min(folds, len(Xa), len(Xb)))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))
    return float(cross_val_score(clf, X, y, cv=StratifiedKFold(k, shuffle=True, random_state=seed)).mean())


def weber_by_arrangement(X, df, counts, max_ratio=1.5, max_pairs=40, folds=3, seed=0) -> list[dict]:
    """df rows aligned with X; columns number, arrangement. Pairs restricted to `counts`."""
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for a, b in itertools.combinations(sorted(counts), 2) if b / a <= max_ratio]
    if len(pairs) > max_pairs:
        pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), max_pairs, replace=False))]
    if len(pairs) < 3:
        return []
    out = []
    num = df["number"].to_numpy()
    for arr in sorted(df["arrangement"].dropna().unique()):
        m = (df["arrangement"] == arr).to_numpy()
        accs = [_pair_acc(X[m & (num == a)], X[m & (num == b)], folds, seed) for a, b in pairs]
        n1, n2 = zip(*pairs)
        out.append(dict(arrangement=arr, n_pairs=len(pairs), mean_pair_acc=float(np.mean(accs)),
                        weber_w=(w := fit_weber(n1, n2, accs)),
                        # w on the search bound = saturated: near-perfect (<=0.01) or at/below chance (>=5)
                        w_at_bound=bool(w <= 0.0101 or w >= 4.99)))
    return out


def transfer_bias(X, df, counts, train_arr="random", pca=0, folds=5, seed=0) -> list[dict]:
    """Readout of log n trained on `train_arr` (all its counts), tested on every arrangement at `counts`."""
    num = df["number"].to_numpy()
    arr = df["arrangement"].to_numpy()
    tr = arr == train_arr
    if tr.sum() < 20:
        return []
    out = []
    probe = fit_probe(X[tr], num[tr], pca)
    for a in sorted(set(arr[~pd.isna(arr)])):
        m = (arr == a) & np.isin(num, counts)
        if m.sum() < 5:
            continue
        if a == train_arr:  # held-out estimate for the training arrangement itself
            idx = np.flatnonzero(tr)
            pred_all = cross_val_predict(make_probe(len(idx), X.shape[1], pca), X[idx].astype(np.float64), np.log(num[idx]),
                                         cv=KFold(min(folds, 5), shuffle=True, random_state=seed))  # rows are sorted by n
            sel = np.isin(num[idx], counts)
            pred, n = pred_all[sel], num[idx][sel]
        else:
            pred, n = probe.predict(X[m].astype(np.float64)), num[m]
        est = np.exp(pred)
        out.append(dict(arrangement=a, n=int(len(n)), log_bias=float(np.mean(pred - np.log(n))),
                        exact_acc=float((np.rint(est) == n).mean()), mae=float(np.abs(np.rint(est) - n).mean()),
                        rho=float(spearmanr(pred, n).statistic) if np.std(pred) > 0 else np.nan))
    return out


def unit_tuning(X, df, alpha=0.01, folds=4, seed=0) -> dict:
    """Factorial rows: number (total) x group_size. Two-way ANOVA per unit + population decoding."""
    tot = df["number"].to_numpy()
    gs = df["group_size"].to_numpy().astype(int)
    T, G = np.unique(tot), np.unique(gs)
    if len(T) < 2 or len(G) < 2:
        return {}
    X = X.astype(np.float64)
    keep = X.std(0) > 1e-8
    X = X[:, keep]
    gm = X.mean(0)
    # sums of squares (unbalanced-safe via cell-mean decomposition; design is balanced by construction)
    ss_t = sum((tot == t).sum() * (X[tot == t].mean(0) - gm) ** 2 for t in T)
    ss_g = sum((gs == g).sum() * (X[gs == g].mean(0) - gm) ** 2 for g in G)
    ss_cells = sum(((tot == t) & (gs == g)).sum() * (X[(tot == t) & (gs == g)].mean(0) - gm) ** 2
                   for t in T for g in G if ((tot == t) & (gs == g)).any())
    ss_tot = ((X - gm) ** 2).sum(0)
    ss_int = np.clip(ss_cells - ss_t - ss_g, 0, None)
    ss_err = np.clip(ss_tot - ss_cells, 1e-12, None)
    df_t, df_g = len(T) - 1, len(G) - 1
    df_i, df_e = df_t * df_g, len(X) - len(T) * len(G)
    if df_e <= 0:
        return {}
    ms_e = ss_err / df_e
    p_t = f_dist.sf((ss_t / df_t) / ms_e, df_t, df_e)
    p_g = f_dist.sf((ss_g / df_g) / ms_e, df_g, df_e)
    p_i = f_dist.sf((ss_int / df_i) / ms_e, df_i, df_e)
    out = dict(n_units=int(keep.sum()), n_images=len(X),
               frac_total=float((p_t < alpha).mean()), frac_group_size=float((p_g < alpha).mean()),
               frac_interaction=float((p_i < alpha).mean()),
               frac_total_only=float(((p_t < alpha) & (p_g >= alpha) & (p_i >= alpha)).mean()),
               frac_group_only=float(((p_g < alpha) & (p_t >= alpha) & (p_i >= alpha)).mean()),
               mean_eta2_total=float((ss_t / ss_tot).mean()), mean_eta2_group_size=float((ss_g / ss_tot).mean()))
    clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    out["decode_total_acc"] = float(cross_val_score(clf(), X, tot, cv=cv).mean())
    out["decode_group_size_acc"] = float(cross_val_score(clf(), X, gs, cv=cv).mean())
    out["chance_total"], out["chance_group_size"] = 1 / len(T), 1 / len(G)
    k = tot // gs
    pk = cross_val_predict(make_probe(len(X), X.shape[1]), X, np.log(k), cv=KFold(folds, shuffle=True, random_state=seed))
    out["rho_n_groups"] = float(spearmanr(pk, k).statistic)
    # does a total decoder trained at one group size work at another? (abstract total)
    accs = []
    for g1, g2 in itertools.permutations(G, 2):
        a, b = gs == g1, gs == g2
        accs.append(clf().fit(X[a], tot[a]).score(X[b], tot[b]))
    out["total_transfer_across_group_size"] = float(np.mean(accs))
    return out
