"""Core analysis for one run: is number decoded more precisely from grouped arrays?

  features of one layer -> ridge regression on log(number), trained separately per arrangement at
  matched counts, cross-validated -> held-out comparisons of nearby counts ("which has more?") ->
  Weber fraction w, with and without the cue covariates.

Comparison model, for held-out images a, b with counts n_a < n_b (max_ratio limits n_b / n_a):
  P(decoder says b > a) = Phi( b_num * d + b_size * dSize + b_spacing * dSpacing )
  d = (n_b - n_a) / sqrt(n_a^2 + n_b^2)      (Halberda & Odic 2015), so w = 1 / b_num
  dSize, dSpacing = differences in log Size and log Spacing, / sqrt(2)      (DeWind et al. 2015)
weber_w uses all terms ("reflects number, not density or contour"); weber_w_raw uses d only.
b_size and b_spacing show how much the decoder relies on the cues: zero for a pure number code.

Written to results/<run>/: core_weber.csv (H1, H1b, H2b, H3), core_groupcount.csv (H2a),
core_photo_test.csv (H3 permutation test, photo runs only).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
from tqdm import tqdm

from ..config import rel, run_dir
from ..models.registry import model_key
from .grouping import matched_counts

W_MIN, W_MAX = 0.01, 5.0  # fitted w is kept in this range; at_bound marks fits that hit it
Z_CLIP = 5.0
ALPHAS = np.logspace(-5, 3, 17)


class RidgeDecoder:
    def __init__(self, ok, mu, sd, z0, weights, intercept, alphas, fallback=None):
        self.ok = ok
        self.mu = mu
        self.sd = sd
        self.z0 = z0
        self.weights = weights
        self.intercept = intercept
        self.alphas = alphas
        self.fallback = fallback

    def predict(self, Xte: np.ndarray, squeeze: bool = True) -> np.ndarray:
        if self.fallback is not None:
            out = np.repeat(self.fallback[None], len(Xte), 0)
            return out[:, 0] if squeeze and out.shape[1] == 1 else out
        Zt = np.clip((Xte[:, self.ok] - self.mu) / self.sd, -Z_CLIP, Z_CLIP).astype(np.float64) - self.z0
        out = Zt @ self.weights + self.intercept
        return out[:, 0] if squeeze and out.shape[1] == 1 else out


def fit_ridge_decoder(Xtr: np.ndarray, Y: np.ndarray) -> RidgeDecoder:
    Y = np.asarray(Y, float)
    Y2 = Y[:, None] if Y.ndim == 1 else Y
    mu, sd = Xtr.mean(0), Xtr.std(0)
    ok = sd > 1e-8
    if not ok.any():
        return RidgeDecoder(ok, mu, sd, None, None, None, None, fallback=Y2.mean(0))
    Z = np.clip((Xtr[:, ok] - mu[ok]) / sd[ok], -Z_CLIP, Z_CLIP).astype(np.float64)
    Z0 = Z.mean(0)
    Z -= Z0
    n, p = Z.shape
    ev, V = np.linalg.eigh(Z @ Z.T / p)
    ev = np.clip(ev, 0, None)
    ym = Y2.mean(0)
    VY = V.T @ (Y2 - ym)
    best = np.full(Y2.shape[1], np.inf)
    best_a = np.zeros(Y2.shape[1])
    C = np.zeros_like(Y2)
    for a in ALPHAS:
        s = 1 / (ev + a)
        c = V @ (s[:, None] * VY)
        loo = a * c / (a * (V ** 2 @ s) - 1 / n)[:, None]
        err = (loo ** 2).mean(0)
        for j in np.flatnonzero(err < best):
            best[j], best_a[j], C[:, j] = err[j], a, c[:, j]
    W = (Z.T @ C) / p
    return RidgeDecoder(ok, mu[ok], sd[ok], Z0, W, ym, best_a)


def ridge_predict(Xtr, Y, Xte) -> np.ndarray:
    """Standardise -> ridge with intercept, penalty chosen by leave-one-out error on the training
    rows. Solved in image space (rows << features). Y may have several columns."""
    Y = np.asarray(Y, float)
    return fit_ridge_decoder(Xtr, Y).predict(Xte, squeeze=(Y.ndim == 1))


def yoke_folds(number, yoke, folds, rng) -> np.ndarray:
    """Fold per row. Images with the same count and yoke share a fold, every fold has every count."""
    f = np.zeros(len(number), int)
    for n in np.unique(number):
        ys = np.unique(yoke[number == n])
        perm = dict(zip(rng.permutation(ys), (np.arange(len(ys)) + rng.integers(folds)) % folds))
        m = number == n
        f[m] = [perm[y] for y in yoke[m]]
    return f


def _comparisons(pred, number, cov, fold, max_ratio):
    """All held-out pairs decoded by the same fold's decoder. Returns (choice, [d, covariate diffs])."""
    ys, xs = [], []
    for f in np.unique(fold):
        i = np.flatnonzero(fold == f)
        a, b = np.meshgrid(i, i, indexing="ij")
        a, b = a.ravel(), b.ravel()
        k = (number[a] < number[b]) & (number[b] <= max_ratio * number[a] + 1e-9)
        a, b = a[k], b[k]
        d = (number[b] - number[a]) / np.sqrt(number[a] ** 2.0 + number[b] ** 2.0)
        xs.append(np.column_stack([d, (cov[b] - cov[a]) / np.sqrt(2)]))
        ys.append(pred[b] > pred[a])
    return np.concatenate(ys), np.vstack(xs)


def fit_choice(y, X) -> np.ndarray:
    """Probit without intercept (a pair has no natural order). Returns the coefficients."""
    s = np.where(y, 1.0, -1.0)
    sc = X.std(0) + np.abs(X.mean(0)) + 1e-12
    Xs = X / sc * s[:, None]

    def nll(b):
        z = Xs @ b
        lp = log_ndtr(z)
        g = np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - lp)
        return -lp.mean(), -(g[:, None] * Xs).mean(0)

    lo = np.full(X.shape[1], -np.inf)
    lo[0] = sc[0] / W_MAX  # w <= W_MAX
    hi = np.full(X.shape[1], np.inf)
    hi[0] = sc[0] / W_MIN
    x0 = np.zeros(X.shape[1])
    x0[0] = np.clip(sc[0] / 0.3, lo[0], hi[0])
    return minimize(nll, x0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi))).x / sc


def weber_from_comparisons(ys, xs, cov_names, decode_rs, n_images, n_counts) -> dict:
    y = np.concatenate(ys)
    Xc = np.vstack(xs)
    b_adj, b_raw = fit_choice(y, Xc), fit_choice(y, Xc[:, :1])
    w, w_raw = 1.0 / b_adj[0], 1.0 / b_raw[0]
    out = dict(
        weber_w=float(w),
        weber_w_raw=float(w_raw),
        at_bound=bool(w < W_MIN * 1.01 or w > W_MAX * 0.99),
        at_bound_raw=bool(w_raw < W_MIN * 1.01 or w_raw > W_MAX * 0.99),
        choice_acc=float(y.mean()),
        decode_r=float(np.mean(decode_rs)),
        n_images=int(n_images),
        n_counts=int(n_counts),
    )
    out.update({f"b_{c[4:]}": float(v) for c, v in zip(cov_names, b_adj[1:])})
    return out


def weber_from_predictions(pred: np.ndarray, df: pd.DataFrame, max_ratio: float = 1.5, folds=None) -> dict:
    num = df["number"].to_numpy()
    cov_names = [c for c in ("log_size", "log_spacing") if c in df and df[c].notna().all()]
    cov = df[cov_names].to_numpy(float).reshape(len(df), -1)
    fold = np.zeros(len(df), int) if folds is None else np.asarray(folds)
    a, b = _comparisons(np.asarray(pred, float), num, cov, fold, max_ratio)
    y_true = np.log(num)
    r = float(np.corrcoef(pred, y_true)[0, 1]) if np.std(pred) > 0 and np.std(y_true) > 0 else 0.0
    return weber_from_comparisons([a], [b], cov_names, [r], len(df), len(np.unique(num)))


def decode_weber(X, df: pd.DataFrame, folds=5, repeats=10, seed=0, max_ratio=1.5) -> dict:
    """One arrangement. Several images may share (number, yoke), i.e. different group sizes: each
    repeat picks one, so every arrangement trains on the same number of images per count."""
    num, yoke = df["number"].to_numpy(), df["yoke"].to_numpy()
    cov_names = [c for c in ("log_size", "log_spacing") if c in df and df[c].notna().all()]
    cov = df[cov_names].to_numpy(float).reshape(len(df), -1)
    ys, xs, rs = [], [], []
    for r in range(repeats):
        rng, pick = np.random.default_rng([seed, r]), np.random.default_rng([seed, r, 1])
        sh = pick.permutation(len(df))
        idx = np.sort(sh[~pd.DataFrame({"n": num[sh], "y": yoke[sh]}).duplicated().to_numpy()])
        n, c, y = num[idx], cov[idx], np.log(num[idx])
        fold = yoke_folds(n, yoke[idx], folds, rng)
        pred = np.zeros(len(idx))
        for f in range(folds):
            te = fold == f
            pred[te] = ridge_predict(X[idx[~te]], y[~te], X[idx[te]])
        a, b = _comparisons(pred, n, c, fold, max_ratio)
        ys.append(a)
        xs.append(b)
        rs.append(np.corrcoef(pred, y)[0, 1] if pred.std() > 0 else 0.0)
    return weber_from_comparisons(ys, xs, cov_names, rs, len(idx), len(np.unique(num)))


def _partial_r(pred, target, others) -> float:
    Z = np.column_stack([np.ones(len(pred)), others])
    res = [v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0] for v in (pred, target)]
    return float(np.corrcoef(*res)[0, 1]) if min(r.std() for r in res) > 1e-9 else 0.0


def decode_group_count(X, df: pd.DataFrame, folds=5, repeats=10, seed=0) -> dict:
    """Factorial set (totals x group sizes). Scores are partial correlations between decoded and true
    value: group count with the total held constant, and total with the group count held constant
    (cue covariates held constant in both). Otherwise one could be read off the other."""
    n, k = df["number"].to_numpy(float), df["n_groups"].to_numpy(float)
    Y = np.column_stack([np.log(k), np.log(n)])
    cov = df[["log_size", "log_spacing"]].to_numpy(float)
    cell = (df["number"] * 100 + df["group_size"]).to_numpy()
    out = []
    for r in range(repeats):
        # same fold for every group size of a yoke: they share item size, hull and icon
        fold = yoke_folds(df["number"].to_numpy(), df["yoke"].to_numpy(), folds, np.random.default_rng([seed, r]))
        P = np.zeros_like(Y)
        for f in range(folds):
            P[fold == f] = ridge_predict(X[fold != f], Y[fold != f], X[fold == f])
        out.append((_partial_r(P[:, 0], Y[:, 0], np.column_stack([Y[:, 1], cov])),
                    _partial_r(P[:, 1], Y[:, 1], np.column_stack([Y[:, 0], cov]))))
    g, t = np.mean(out, 0)
    return dict(r_group_count=float(g), r_total=float(t), n_images=len(df), n_cells=int(len(np.unique(cell))))


def photo_test(X, df, acfg, seed) -> dict:
    """H3: permutation test. Layout labels are shuffled within count x (people or not), and both
    decoders are refitted each time. Statistic: log(w_scattered / w_grouped), > 0 = grouping helps."""
    from joblib import Parallel, delayed

    B = int(acfg.get("permutations", 1000))
    kw = dict(folds=acfg["folds"], repeats=2, seed=seed, max_ratio=acfg["max_ratio"])
    lay = df["arrangement"].to_numpy()
    strata = df.groupby(["number", df["category"].eq("people")]).ngroup().to_numpy()

    def stat(labels):
        w = []
        for a in ("scattered", "grouped"):
            m = labels == a
            d = df[m].copy()
            d["yoke"] = d.groupby("number").cumcount()
            w.append(decode_weber(X[m], d, **kw)["weber_w"])
        return float(np.log(w[0] / w[1]))

    def perm(b):
        rng, l2 = np.random.default_rng([seed, 7, b]), lay.copy()
        for s in np.unique(strata):
            i = np.flatnonzero(strata == s)
            l2[i] = lay[rng.permutation(i)]
        return stat(l2)

    obs = stat(lay)
    null = np.array(Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))(
        delayed(perm)(b) for b in range(B)))
    return dict(advantage=obs, p_greater=float((1 + (null >= obs).sum()) / (1 + B)),
                p_less=float((1 + (null <= obs).sum()) / (1 + B)),
                null_lo=float(np.quantile(null, 0.025)), null_hi=float(np.quantile(null, 0.975)),
                permutations=B, n_per_layout=int((lay == "grouped").sum()))


def primary_layer(cfg: dict, layers: list[str], m: dict | None = None) -> str:
    """The layer H1, H1b and H3 are tested at: the model's own `primary_layer`, else the config's if the
    model has it (avgpool for ResNets), else the model's last readout layer."""
    for ln in ((m or {}).get("primary_layer"), cfg["analysis"].get("primary_layer")):
        if ln in layers:
            return ln
    return layers[-1]


def run_core(cfg: dict, man: pd.DataFrame) -> dict[str, pd.DataFrame]:
    acfg, rd, seed = cfg["analysis"], run_dir(cfg), cfg["seed"]
    kw = dict(folds=acfg["folds"], repeats=acfg["repeats"], seed=seed, max_ratio=acfg["max_ratio"])
    sets = []  # (item, {arrangement: row index})
    fac = []
    if "yoke" not in man or man["yoke"].isna().all():
        raise SystemExit("the core analysis needs matched stimuli: set stimuli.jitter (see configs/default.yaml)")
    for item, d in man[man["item"].notna() & man["yoke"].notna()].groupby("item"):  # yoke: matched rows only
        arrs = [a for a in ("random", "groups", "grid", "scattered", "grouped") if (d["arrangement"] == a).any()]
        if len(arrs) >= 2:
            d1 = d[d["arrangement"].isin(arrs)]
            counts = matched_counts(d1, arrs, acfg["folds"])
            print(f"[core] {item}: matched counts {counts.tolist()}")
            sets.append((item, {a: d1.index[(d1["arrangement"] == a) & d1["number"].isin(counts)].to_numpy() for a in arrs}))
        f = d[d["arrangement"] == "factorial"]
        if len(f):
            fac.append((item, f.index.to_numpy()))
    weber, gcount, photo = [], [], []
    for m in cfg["models"]:
        key = model_key(m)
        meta = json.loads((rd / "features" / f"{key}.json").read_text())
        F = np.load(rd / "features" / f"{key}.npz")
        layers = meta["layers"]
        prim = primary_layer(cfg, layers, m)
        for li, ln in enumerate(tqdm(layers, desc=f"core {key}")):
            X = F[f"L::{ln}"].astype(np.float32)
            tag = dict(seed=seed, model=key, untrained=meta["untrained"], layer=ln, layer_idx=li,
                       depth=li / max(1, len(layers) - 1), is_primary=ln == prim)
            for item, arrs in sets:
                for a, idx in arrs.items():
                    weber.append(dict(tag, item=item, arrangement=a, **decode_weber(X[idx], man.loc[idx], **kw)))
                if "grouped" in arrs and ln == prim:
                    idx = np.concatenate([arrs["scattered"], arrs["grouped"]])
                    photo.append(dict(tag, **photo_test(X[idx], man.loc[idx].reset_index(drop=True), acfg, seed)))
            for item, idx in fac:
                gcount.append(dict(tag, item=item, **decode_group_count(
                    X[idx], man.loc[idx], acfg["folds"], acfg["repeats"], seed)))
    out = {"core_weber": pd.DataFrame(weber), "core_groupcount": pd.DataFrame(gcount), "core_photo_test": pd.DataFrame(photo)}
    # Run for a subset of models (--model): one file per model, so parallel jobs never write the same file.
    suffix = "__" + "+".join(model_key(m) for m in cfg["models"]) if cfg.get("_model_subset") else ""
    for k, d in out.items():
        if not d.empty:
            d.to_csv(rd / f"{k}{suffix}.csv", index=False)
    print(f"[core] tables in {rel(rd)}")
    return out
