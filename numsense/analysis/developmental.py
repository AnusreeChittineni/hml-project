from __future__ import annotations

import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import rel, run_dir
from .grouping import matched_counts
from .groupitizing import _partial_r, decode_weber, fit_ridge_decoder, primary_layer, ridge_predict, yoke_folds


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    sst = float(((y_true - y_true.mean()) ** 2).sum())
    if sst <= 1e-12:
        return np.nan
    return float(1.0 - ((y_true - y_pred) ** 2).sum() / sst)


def _reg_stats(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, float]:
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 0 and np.std(y_true) > 0 else 0.0
    r2 = _r2(y_true, y_pred)
    mae = float(np.abs(y_pred - y_true).mean())
    rmse = float(np.sqrt(((y_pred - y_true) ** 2).mean()))
    return r, r2, mae, rmse


def decode_id_total(X: np.ndarray, df: pd.DataFrame, folds: int = 5, repeats: int = 5, seed: int = 0) -> dict:
    num = df["number"].to_numpy()
    yoke = df["yoke"].to_numpy()
    eff_folds = max(2, min(folds, int(df.groupby("number")["yoke"].nunique().min())))
    rs, r2s, maes_log, rmses_log, maes_n, accs = [], [], [], [], [], []
    for rep in range(repeats):
        rng = np.random.default_rng([seed, 101, rep])
        pick = np.random.default_rng([seed, 101, rep, 1])
        sh = pick.permutation(len(df))
        idx = np.sort(sh[~pd.DataFrame({"n": num[sh], "y": yoke[sh]}).duplicated().to_numpy()])
        n = num[idx]
        y = np.log(n.astype(np.float64))
        fold = yoke_folds(n, yoke[idx], eff_folds, rng)
        pred = np.zeros(len(idx), dtype=np.float64)
        for f in range(eff_folds):
            te = fold == f
            pred[te] = ridge_predict(X[idx[~te]], y[~te], X[idx[te]])
        r, r2, ml, rl = _reg_stats(y, pred)
        pred_n = np.exp(np.clip(pred, -20.0, 20.0))
        rs.append(r)
        r2s.append(r2)
        maes_log.append(ml)
        rmses_log.append(rl)
        maes_n.append(float(np.abs(pred_n - n).mean()))
        accs.append(float((np.rint(pred_n) == n).mean()))
    return dict(
        id_total_r=float(np.mean(rs)),
        id_total_r2=float(np.mean(r2s)),
        id_total_mae_log=float(np.mean(maes_log)),
        id_total_rmse_log=float(np.mean(rmses_log)),
        id_total_mae_count=float(np.mean(maes_n)),
        id_total_exact_acc=float(np.mean(accs)),
        id_total_n=int(len(idx)),
    )


def decode_factorial_representations(X: np.ndarray, df: pd.DataFrame, folds: int = 5,
                                     repeats: int = 10, seed: int = 0) -> dict:
    if df.empty or df["number"].nunique() < 2 or df["group_size"].nunique() < 2:
        return {}
    tot = df["number"].to_numpy(dtype=np.float64)
    gs = df["group_size"].to_numpy(dtype=np.float64)
    ng = df["n_groups"].to_numpy(dtype=np.float64)
    yoke = df["yoke"].to_numpy()
    Y = np.column_stack([np.log(tot), np.log(ng), np.log(gs)])
    cov_names = [c for c in ("log_size", "log_spacing") if c in df and df[c].notna().all()]
    cov = df[cov_names].to_numpy(dtype=np.float64).reshape(len(df), -1)
    eff_folds = max(2, min(folds, int(df.groupby("number")["yoke"].nunique().min())))

    metrics_acc = {k: [] for k in (
        "r_total", "r2_total", "mae_log_total", "rmse_log_total",
        "r_group_count", "r2_group_count", "mae_log_group_count", "rmse_log_group_count",
        "r_group_size", "r2_group_size", "mae_log_group_size", "rmse_log_group_size",
        "r_total_partial_ngroups", "r_total_partial_groupsize",
        "r_group_count_partial_total", "r_group_size_partial_total", "r_group_size_partial_ngroups",
        "ngroups_within_total_r",
    )}

    for rep in range(repeats):
        fold = yoke_folds(df["number"].to_numpy(), yoke, eff_folds, np.random.default_rng([seed, 202, rep]))
        P = np.zeros_like(Y)
        for f in range(eff_folds):
            te = fold == f
            P[te] = ridge_predict(X[~te], Y[~te], X[te])
        for idx_q, qname in ((0, "total"), (1, "group_count"), (2, "group_size")):
            r, r2, mae, rmse = _reg_stats(Y[:, idx_q], P[:, idx_q])
            metrics_acc[f"r_{qname}"].append(r)
            metrics_acc[f"r2_{qname}"].append(r2)
            metrics_acc[f"mae_log_{qname}"].append(mae)
            metrics_acc[f"rmse_log_{qname}"].append(rmse)

        c_tot_ng = np.column_stack([Y[:, 1], cov]) if cov.shape[1] else Y[:, 1:2]
        c_tot_gs = np.column_stack([Y[:, 2], cov]) if cov.shape[1] else Y[:, 2:3]
        c_ng_tot = np.column_stack([Y[:, 0], cov]) if cov.shape[1] else Y[:, 0:1]
        c_gs_tot = np.column_stack([Y[:, 0], cov]) if cov.shape[1] else Y[:, 0:1]
        c_gs_ng = np.column_stack([Y[:, 1], cov]) if cov.shape[1] else Y[:, 1:2]

        metrics_acc["r_total_partial_ngroups"].append(_partial_r(P[:, 0], Y[:, 0], c_tot_ng))
        metrics_acc["r_total_partial_groupsize"].append(_partial_r(P[:, 0], Y[:, 0], c_tot_gs))
        metrics_acc["r_group_count_partial_total"].append(_partial_r(P[:, 1], Y[:, 1], c_ng_tot))
        metrics_acc["r_group_size_partial_total"].append(_partial_r(P[:, 2], Y[:, 2], c_gs_tot))
        metrics_acc["r_group_size_partial_ngroups"].append(_partial_r(P[:, 2], Y[:, 2], c_gs_ng))

        within_rs = []
        for t in np.unique(tot):
            m = tot == t
            if m.sum() >= 4 and np.std(P[m, 1]) > 0 and np.std(Y[m, 1]) > 0:
                within_rs.append(float(np.corrcoef(P[m, 1], Y[m, 1])[0, 1]))
        metrics_acc["ngroups_within_total_r"].append(float(np.mean(within_rs)) if within_rs else np.nan)

    out = {k: float(np.nanmean(v)) for k, v in metrics_acc.items()}

    uniq_gs = np.unique(gs)
    cross_tot_r, cross_tot_r2 = [], []
    for g_tr in uniq_gs:
        tr_m = gs == g_tr
        te_m = gs != g_tr
        dec = fit_ridge_decoder(X[tr_m], Y[tr_m, 0])
        p = dec.predict(X[te_m])
        r, r2, _, _ = _reg_stats(Y[te_m, 0], p)
        cross_tot_r.append(r)
        cross_tot_r2.append(r2)
    out["total_cross_gs_r"] = float(np.mean(cross_tot_r))
    out["total_cross_gs_r2"] = float(np.mean(cross_tot_r2))

    uniq_tot = np.unique(tot)
    cross_gs_r, cross_gs_r2 = [], []
    for t_te in uniq_tot:
        tr_m = tot != t_te
        te_m = tot == t_te
        dec = fit_ridge_decoder(X[tr_m], Y[tr_m, 2])
        p = dec.predict(X[te_m])
        r, r2, _, _ = _reg_stats(Y[te_m, 2], p)
        cross_gs_r.append(r)
        cross_gs_r2.append(r2)
    out["gs_cross_total_r"] = float(np.mean(cross_gs_r))
    out["gs_cross_total_r2"] = float(np.mean(cross_gs_r2))
    out["factorial_n"] = int(len(df))
    out["factorial_cells"] = int(len(np.unique(df["number"] * 100 + df["group_size"])))
    return out


def decode_id_groups_subset(X: np.ndarray, df: pd.DataFrame, folds: int = 5,
                            repeats: int = 5, seed: int = 0) -> dict:
    sub = df[(df["arrangement"] == "groups") & df["group_size"].notna() & df["n_groups"].notna()].copy()
    if len(sub) < 12 or sub["number"].nunique() < 3 or sub["group_size"].nunique() < 2:
        return {}
    num = sub["number"].to_numpy(dtype=np.float64)
    ng = sub["n_groups"].to_numpy(dtype=np.float64)
    gs = sub["group_size"].to_numpy(dtype=np.float64)
    yoke = sub["yoke"].to_numpy()
    Y = np.column_stack([np.log(num), np.log(ng), np.log(gs)])
    cov_names = [c for c in ("log_size", "log_spacing") if c in sub and sub[c].notna().all()]
    cov = sub[cov_names].to_numpy(dtype=np.float64).reshape(len(sub), -1)
    eff_folds = max(2, min(folds, int(sub.groupby("number")["yoke"].nunique().min())))

    res = {k: [] for k in (
        "id_groups_r_total", "id_groups_r_ngroups", "id_groups_r_groupsize",
        "id_groups_r_ngroups_partial_total", "id_groups_r_groupsize_partial_total",
        "id_groups_r_total_partial_ngroups",
    )}
    for rep in range(repeats):
        fold = yoke_folds(sub["number"].to_numpy(), yoke, eff_folds, np.random.default_rng([seed, 303, rep]))
        P = np.zeros_like(Y)
        for f in range(eff_folds):
            te = fold == f
            P[te] = ridge_predict(X[~te], Y[~te], X[te])
        res["id_groups_r_total"].append(_reg_stats(Y[:, 0], P[:, 0])[0])
        res["id_groups_r_ngroups"].append(_reg_stats(Y[:, 1], P[:, 1])[0])
        res["id_groups_r_groupsize"].append(_reg_stats(Y[:, 2], P[:, 2])[0])
        c_tot = np.column_stack([Y[:, 0], cov]) if cov.shape[1] else Y[:, 0:1]
        c_ng = np.column_stack([Y[:, 1], cov]) if cov.shape[1] else Y[:, 1:2]
        res["id_groups_r_ngroups_partial_total"].append(_partial_r(P[:, 1], Y[:, 1], c_tot))
        res["id_groups_r_groupsize_partial_total"].append(_partial_r(P[:, 2], Y[:, 2], c_tot))
        res["id_groups_r_total_partial_ngroups"].append(_partial_r(P[:, 0], Y[:, 0], c_ng))
    return {k: float(np.mean(v)) for k, v in res.items()}


def run_developmental_analysis(cfg: dict, man: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    rd = run_dir(cfg)
    fdir = rd / "features_dev"
    idx_path = fdir / "index.csv"
    eval_path = fdir / "eval_manifest.csv"
    if not idx_path.exists() or not eval_path.exists():
        raise SystemExit(f"Missing {rel(idx_path)}: run dev-extract first")

    index_df = pd.read_csv(idx_path)
    eval_df = pd.read_csv(eval_path)
    acfg = cfg["analysis"]
    seed = int(cfg["seed"])
    folds = int(acfg.get("folds", 5))
    repeats = int(acfg.get("repeats", 10))
    max_ratio = float(acfg.get("max_ratio", 1.5))
    prim_layer = acfg.get("primary_layer", "avgpool")

    id_df = eval_df[eval_df["split"] == "id_test"].copy()
    arrs = [a for a in ("random", "groups", "grid") if (id_df["arrangement"] == a).any()]
    id_matched = matched_counts(id_df, arrs, folds)
    if len(id_matched) < 3:
        id_matched = matched_counts(id_df, arrs, 2)
    id_arr_idx = {
        a: id_df.index[(id_df["arrangement"] == a) & id_df["number"].isin(id_matched)].to_numpy()
        for a in arrs
    }
    id_all_idx = id_df.index.to_numpy()
    id_groups_idx = id_df.index[id_df["arrangement"] == "groups"].to_numpy()
    fac_df = eval_df[eval_df["split"] == "factorial"].copy()
    fac_idx = fac_df.index.to_numpy()

    weber_rows, repr_rows = [], []

    for _, row in index_df.iterrows():
        cond = str(row["condition"])
        tag = str(row["tag"])
        npz_name = f"{cond}.npz" if cond == "imagenet" else f"{cond}__{tag}.npz"
        F = np.load(fdir / npz_name)
        layers = json.loads((fdir / npz_name).with_suffix(".json").read_text())["layers"]
        prim = primary_layer(cfg, layers) if prim_layer in layers else layers[-1]
        base_tag = dict(
            seed=seed,
            condition=cond,
            regime=row["regime"],
            tag=tag,
            epoch=int(row["epoch"]),
            is_best_val=bool(row["is_best_val"]),
            is_final=bool(row.get("is_final", False)),
            untrained=bool(row["untrained"]),
            pretrained=bool(row["pretrained"]),
            ckpt_hash=row["ckpt_hash"],
        )
        for li, ln in enumerate(tqdm(layers, desc=f"dev-analyze {cond} {tag}")):
            X = F[f"L::{ln}"].astype(np.float32)
            ltag = dict(
                base_tag,
                layer=ln,
                layer_idx=li,
                depth=li / max(1, len(layers) - 1),
                is_primary=(ln == prim),
            )
            for a, idx in id_arr_idx.items():
                wres = decode_weber(X[idx], eval_df.loc[idx], folds=folds, repeats=repeats, seed=seed, max_ratio=max_ratio)
                weber_rows.append(dict(ltag, split="id_test", count_range="id", item="dots", arrangement=a, **wres))

            r_row = dict(ltag)
            r_row.update(decode_id_total(X[id_all_idx], eval_df.loc[id_all_idx], folds=folds, repeats=min(5, repeats), seed=seed))
            if len(fac_idx):
                r_row.update(decode_factorial_representations(X[fac_idx], eval_df.loc[fac_idx], folds=folds, repeats=repeats, seed=seed))
            if len(id_groups_idx):
                r_row.update(decode_id_groups_subset(X[id_groups_idx], eval_df.loc[id_groups_idx], folds=folds, repeats=min(5, repeats), seed=seed))
            repr_rows.append(r_row)

    weber_df = pd.DataFrame(weber_rows)
    repr_df = pd.DataFrame(repr_rows)
    adv_df = pd.DataFrame()
    if not weber_df.empty:
        pidx = ["seed", "condition", "regime", "tag", "epoch", "is_best_val", "is_final",
                "untrained", "pretrained", "layer", "layer_idx", "depth", "is_primary", "split", "count_range", "item"]
        p = weber_df.pivot_table(index=pidx, columns="arrangement", values="weber_w").reset_index()
        p_raw = weber_df.pivot_table(index=pidx, columns="arrangement", values="weber_w_raw").reset_index()
        if {"random", "groups"} <= set(p.columns):
            p["adv_groups"] = np.log(p["random"] / p["groups"])
            p["adv_groups_raw"] = np.log(p_raw["random"] / p_raw["groups"])
        if {"random", "grid"} <= set(p.columns):
            p["adv_grid"] = np.log(p["random"] / p["grid"])
            p["adv_grid_raw"] = np.log(p_raw["random"] / p_raw["grid"])
        if {"groups", "grid"} <= set(p.columns):
            p["grid_vs_groups"] = np.log(p["groups"] / p["grid"])
        adv_df = p

    weber_df.to_csv(rd / "dev_weber.csv", index=False)
    repr_df.to_csv(rd / "dev_representations.csv", index=False)
    adv_df.to_csv(rd / "dev_advantage.csv", index=False)
    print(f"[dev-analyze] developmental tables in {rel(rd)}")
    return dict(dev_weber=weber_df, dev_representations=repr_df, dev_advantage=adv_df)
