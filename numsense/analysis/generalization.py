from __future__ import annotations

import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import rel, run_dir
from ..models.train_scratch import regression_metrics
from .grouping import matched_counts
from .groupitizing import (
    _comparisons,
    fit_ridge_decoder,
    primary_layer,
    ridge_predict,
    weber_from_comparisons,
    weber_from_predictions,
    yoke_folds,
)


def _baseline_metrics(train_nums: np.ndarray, eval_nums: np.ndarray) -> list[dict]:
    mean_c = float(np.mean(train_nums))
    med_c = float(np.median(train_nums))
    log_mean_c = float(np.exp(np.mean(np.log(train_nums))))
    rows = []
    for name, val in (
        ("baseline_train_mean", mean_c),
        ("baseline_train_median", med_c),
        ("baseline_train_log_mean", log_mean_c),
    ):
        pred_log = np.full(len(eval_nums), np.log(val), dtype=np.float64)
        m = regression_metrics(pred_log, eval_nums)
        rows.append(dict(baseline=name, baseline_pred_n=val, **m))
    return rows


def evaluate_behavioral_generalization(cfg: dict, man: pd.DataFrame, eval_df: pd.DataFrame,
                                       index_df: pd.DataFrame, fdir) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed = int(cfg["seed"])
    max_ratio = float(cfg["analysis"].get("max_ratio", 1.5))
    folds = int(cfg["analysis"].get("folds", 5))
    train_nums_mixed = man.loc[man["split"] == "train_mixed", "number"].to_numpy(dtype=np.float64)
    train_nums_rand = man.loc[man["split"] == "train_random", "number"].to_numpy(dtype=np.float64)
    if len(train_nums_mixed) == 0:
        train_nums_mixed = train_nums_rand
    if len(train_nums_rand) == 0:
        train_nums_rand = train_nums_mixed

    split_dfs = {}
    matched_map = {}
    for sp in ("id_test", "ood_test"):
        sub = eval_df[eval_df["split"] == sp].copy()
        arrs = [a for a in ("random", "groups", "grid") if (sub["arrangement"] == a).any()]
        mc = matched_counts(sub, arrs, folds)
        if len(mc) < 3:
            mc = matched_counts(sub, arrs, 2)
        split_dfs[sp] = sub
        matched_map[sp] = set(int(x) for x in mc)

    beh_rows, beh_weber_rows, pred_frames = [], [], []

    for sp, sub in split_dfs.items():
        mc_set = matched_map[sp]
        tr_ref = train_nums_mixed if len(train_nums_mixed) else np.array(cfg["developmental"]["train_numbers"], float)
        for scope, mask in (
            ("all", np.ones(len(sub), dtype=bool)),
            ("matched", sub["number"].isin(mc_set).to_numpy()),
        ):
            s_df = sub[mask]
            if s_df.empty:
                continue
            for b in _baseline_metrics(tr_ref, s_df["number"].to_numpy(dtype=np.float64)):
                beh_rows.append(dict(
                    seed=seed, condition=b["baseline"], regime="baseline", tag="constant",
                    epoch=-1, is_best_val=False, is_final=False, untrained=False,
                    split=sp, count_scope=scope, arrangement="all",
                    **{k: v for k, v in b.items() if k not in ("baseline", "baseline_pred_n")},
                ))

    for _, row in index_df.iterrows():
        cond = str(row["condition"])
        if cond == "imagenet":
            continue
        tag = str(row["tag"])
        npz_name = f"{cond}__{tag}.npz"
        F = np.load(fdir / npz_name)
        if "pred_log" not in F.files:
            continue
        pred_log_all = F["pred_log"].astype(np.float64)
        meta_base = dict(
            seed=seed,
            condition=cond,
            regime=row["regime"],
            tag=tag,
            epoch=int(row["epoch"]),
            is_best_val=bool(row["is_best_val"]),
            is_final=bool(row.get("is_final", False)),
            untrained=bool(row["untrained"]),
        )
        keep_preds = bool(meta_base["is_final"] or meta_base["is_best_val"] or meta_base["epoch"] == 0)

        for sp in ("id_test", "ood_test"):
            sub = split_dfs[sp]
            mc_set = matched_map[sp]
            for scope, mask_scope in (
                ("all", np.ones(len(sub), dtype=bool)),
                ("matched", sub["number"].isin(mc_set).to_numpy()),
            ):
                s_sub = sub[mask_scope]
                if s_sub.empty:
                    continue
                idx_all = s_sub.index.to_numpy()
                m_all = regression_metrics(pred_log_all[idx_all], s_sub["number"].to_numpy())
                beh_rows.append(dict(meta_base, split=sp, count_scope=scope, arrangement="all", **m_all))

                for arr in ("random", "groups", "grid"):
                    a_sub = s_sub[s_sub["arrangement"] == arr]
                    if a_sub.empty:
                        continue
                    idx_a = a_sub.index.to_numpy()
                    m_a = regression_metrics(pred_log_all[idx_a], a_sub["number"].to_numpy())
                    beh_rows.append(dict(meta_base, split=sp, count_scope=scope, arrangement=arr, **m_a))
                    if scope == "matched" and a_sub["number"].nunique() >= 3:
                        w_a = weber_from_predictions(pred_log_all[idx_a], a_sub, max_ratio=max_ratio)
                        beh_weber_rows.append(dict(meta_base, split=sp, arrangement=arr, **w_a))

        if keep_preds:
            sub_io = eval_df[eval_df["split"].isin(["id_test", "ood_test"])].copy()
            idx_io = sub_io.index.to_numpy()
            p_df = sub_io[["image_path", "split", "number", "arrangement", "yoke", "yoke_uid"]].copy()
            for c in ("group_size", "n_groups", "log_size", "log_spacing"):
                if c in sub_io.columns:
                    p_df[c] = sub_io[c]
            for k, v in meta_base.items():
                p_df[k] = v
            p_df["pred_log"] = pred_log_all[idx_io]
            p_df["pred_n"] = np.exp(np.clip(pred_log_all[idx_io], -20.0, 20.0))
            p_df["pred_rounded"] = np.rint(p_df["pred_n"])
            p_df["signed_err"] = p_df["pred_n"] - p_df["number"]
            p_df["abs_err"] = np.abs(p_df["signed_err"])
            p_df["rel_err"] = p_df["abs_err"] / p_df["number"]
            pred_frames.append(p_df)

    beh_df = pd.DataFrame(beh_rows)
    beh_weber_df = pd.DataFrame(beh_weber_rows)
    preds_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    return beh_df, beh_weber_df, preds_df


def _ood_decoder_eval(X: np.ndarray, id_df: pd.DataFrame, ood_df: pd.DataFrame,
                      arr: str, id_matched: np.ndarray, ood_matched: np.ndarray,
                      folds: int, repeats: int, seed: int, max_ratio: float) -> tuple[dict, dict, pd.DataFrame]:
    id_sub = id_df[(id_df["arrangement"] == arr) & id_df["number"].isin(id_matched)].copy()
    ood_sub = ood_df[(ood_df["arrangement"] == arr) & ood_df["number"].isin(ood_matched)].copy()
    assert set(id_sub["number"]).isdisjoint(set(ood_sub["number"]))

    id_num, id_yoke = id_sub["number"].to_numpy(), id_sub["yoke"].to_numpy()
    ood_num, ood_yoke = ood_sub["number"].to_numpy(), ood_sub["yoke"].to_numpy()
    cov_names = [c for c in ("log_size", "log_spacing") if c in id_sub and id_sub[c].notna().all()]
    id_cov = id_sub[cov_names].to_numpy(float).reshape(len(id_sub), -1)
    ood_cov = ood_sub[cov_names].to_numpy(float).reshape(len(ood_sub), -1)

    id_ys, id_xs, id_rs = [], [], []
    ood_ys, ood_xs, ood_rs = [], [], []
    id_reg_list, ood_reg_list = [], []
    ood_pred_accum = np.zeros(len(ood_sub), dtype=np.float64)
    ood_pred_counts = np.zeros(len(ood_sub), dtype=np.int32)

    eff_folds = max(2, min(folds, int(id_sub.groupby("number")["yoke"].nunique().min())))

    for r in range(repeats):
        rng_f = np.random.default_rng([seed, 404, r])
        pick_id = np.random.default_rng([seed, 405, r])
        pick_ood = np.random.default_rng([seed, 406, r])

        sh_id = pick_id.permutation(len(id_sub))
        loc_id = np.sort(sh_id[~pd.DataFrame({"n": id_num[sh_id], "y": id_yoke[sh_id]}).duplicated().to_numpy()])
        idx_id = id_sub.index.to_numpy()[loc_id]

        sh_ood = pick_ood.permutation(len(ood_sub))
        loc_ood = np.sort(sh_ood[~pd.DataFrame({"n": ood_num[sh_ood], "y": ood_yoke[sh_ood]}).duplicated().to_numpy()])
        idx_ood = ood_sub.index.to_numpy()[loc_ood]

        n_id = id_num[loc_id]
        y_id = np.log(n_id.astype(np.float64))
        c_id = id_cov[loc_id]
        fold_id = yoke_folds(n_id, id_yoke[loc_id], eff_folds, rng_f)

        pred_id_cv = np.zeros(len(loc_id), dtype=np.float64)
        for f in range(eff_folds):
            te = fold_id == f
            pred_id_cv[te] = ridge_predict(X[idx_id[~te]], y_id[~te], X[idx_id[te]])
        a_id, b_id = _comparisons(pred_id_cv, n_id, c_id, fold_id, max_ratio)
        id_ys.append(a_id)
        id_xs.append(b_id)
        id_rs.append(float(np.corrcoef(pred_id_cv, y_id)[0, 1]) if pred_id_cv.std() > 0 else 0.0)
        id_reg_list.append(regression_metrics(pred_id_cv, n_id))

        frozen_decoder = fit_ridge_decoder(X[idx_id], y_id)
        pred_ood = frozen_decoder.predict(X[idx_ood])
        n_ood = ood_num[loc_ood]
        y_ood = np.log(n_ood.astype(np.float64))
        c_ood = ood_cov[loc_ood]
        fold_ood = np.zeros(len(loc_ood), dtype=int)
        a_ood, b_ood = _comparisons(pred_ood, n_ood, c_ood, fold_ood, max_ratio)
        ood_ys.append(a_ood)
        ood_xs.append(b_ood)
        ood_rs.append(float(np.corrcoef(pred_ood, y_ood)[0, 1]) if pred_ood.std() > 0 else 0.0)
        ood_reg_list.append(regression_metrics(pred_ood, n_ood))

        ood_pred_accum[loc_ood] += pred_ood
        ood_pred_counts[loc_ood] += 1

    id_w = weber_from_comparisons(id_ys, id_xs, cov_names, id_rs, len(loc_id), len(np.unique(id_num)))
    ood_w = weber_from_comparisons(ood_ys, ood_xs, cov_names, ood_rs, len(loc_ood), len(np.unique(ood_num)))

    id_reg_mean = {k: float(np.nanmean([m[k] for m in id_reg_list])) for k in id_reg_list[0]}
    ood_reg_mean = {k: float(np.nanmean([m[k] for m in ood_reg_list])) for k in ood_reg_list[0]}

    id_out = {**id_w, **id_reg_mean}
    ood_out = {**ood_w, **ood_reg_mean}

    valid_m = ood_pred_counts > 0
    img_col = ood_sub["image_path"].to_numpy()[valid_m] if "image_path" in ood_sub else np.arange(valid_m.sum())
    pred_mean_df = pd.DataFrame(
        dict(
            image_path=img_col,
            number=ood_num[valid_m],
            arrangement=arr,
            pred_log=(ood_pred_accum[valid_m] / ood_pred_counts[valid_m]),
        )
    )
    pred_mean_df["pred_n"] = np.exp(np.clip(pred_mean_df["pred_log"], -20.0, 20.0))
    return id_out, ood_out, pred_mean_df


def _full_range_extrapolation(X: np.ndarray, id_df: pd.DataFrame, ood_df: pd.DataFrame,
                              folds: int, seed: int) -> pd.DataFrame:
    rows = []
    for arr in ("random", "groups", "grid"):
        id_a = id_df[id_df["arrangement"] == arr].copy()
        ood_a = ood_df[ood_df["arrangement"] == arr].copy()
        if id_a.empty or ood_a.empty:
            continue
        id_idx = id_a.index.to_numpy()
        ood_idx = ood_a.index.to_numpy()
        y_id = np.log(id_a["number"].to_numpy(dtype=np.float64))
        eff_folds = max(2, min(folds, int(id_a.groupby("number")["yoke"].nunique().min())))
        fold = yoke_folds(id_a["number"].to_numpy(), id_a["yoke"].to_numpy(), eff_folds, np.random.default_rng([seed, 505]))
        pred_id = np.zeros(len(id_a), dtype=np.float64)
        for f in range(eff_folds):
            te = fold == f
            pred_id[te] = ridge_predict(X[id_idx[~te]], y_id[~te], X[id_idx[te]])
        dec = fit_ridge_decoder(X[id_idx], y_id)
        pred_ood = dec.predict(X[ood_idx])

        for split_name, sub_df, plog in (("id_test", id_a, pred_id), ("ood_test", ood_a, pred_ood)):
            d = sub_df[["image_path", "split", "number", "arrangement", "yoke", "yoke_uid"]].copy()
            d["pred_log"] = plog
            d["pred_n"] = np.exp(np.clip(plog, -20.0, 20.0))
            rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_generalization_analysis(cfg: dict, man: pd.DataFrame) -> dict[str, pd.DataFrame]:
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
    ood_df = eval_df[eval_df["split"] == "ood_test"].copy()
    if id_df.empty or ood_df.empty:
        raise ValueError("id_test and ood_test splits are required for generalization analysis")
    assert set(id_df["number"].astype(int)).isdisjoint(set(ood_df["number"].astype(int)))

    arrs = [a for a in ("random", "groups", "grid") if (id_df["arrangement"] == a).any() and (ood_df["arrangement"] == a).any()]
    id_matched = matched_counts(id_df, arrs, folds)
    if len(id_matched) < 3:
        id_matched = matched_counts(id_df, arrs, 2)
    ood_matched = matched_counts(ood_df, arrs, folds)
    if len(ood_matched) < 3:
        ood_matched = matched_counts(ood_df, arrs, 2)

    beh_df, beh_weber_df, beh_preds_df = evaluate_behavioral_generalization(cfg, man, eval_df, index_df, fdir)

    repr_ood_rows, repr_adv_rows, repr_pred_frames = [], [], []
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
        keep_full_preds = bool(
            cond == "imagenet" or base_tag["is_final"] or base_tag["is_best_val"] or base_tag["epoch"] == 0
        )

        for li, ln in enumerate(tqdm(layers, desc=f"ood-analyze {cond} {tag}")):
            X = F[f"L::{ln}"].astype(np.float32)
            ltag = dict(
                base_tag,
                layer=ln,
                layer_idx=li,
                depth=li / max(1, len(layers) - 1),
                is_primary=(ln == prim),
            )
            w_by_split = {"id_test": {}, "ood_test": {}}
            w_raw_by_split = {"id_test": {}, "ood_test": {}}
            for arr in arrs:
                id_out, ood_out, _ = _ood_decoder_eval(
                    X, id_df, ood_df, arr, id_matched, ood_matched, folds, repeats, seed, max_ratio
                )
                repr_ood_rows.append(dict(ltag, split="id_test", count_range="id_matched", arrangement=arr, **id_out))
                repr_ood_rows.append(dict(ltag, split="ood_test", count_range="ood_matched", arrangement=arr, **ood_out))
                w_by_split["id_test"][arr] = id_out["weber_w"]
                w_by_split["ood_test"][arr] = ood_out["weber_w"]
                w_raw_by_split["id_test"][arr] = id_out["weber_w_raw"]
                w_raw_by_split["ood_test"][arr] = ood_out["weber_w_raw"]

            for sp_name, cr_name in (("id_test", "id_matched"), ("ood_test", "ood_matched")):
                wb = w_by_split[sp_name]
                wr = w_raw_by_split[sp_name]
                if "random" in wb and "groups" in wb:
                    adv_row = dict(
                        ltag,
                        split=sp_name,
                        count_range=cr_name,
                        w_random=wb["random"],
                        w_groups=wb["groups"],
                        w_grid=wb.get("grid", np.nan),
                        adv_groups=float(np.log(wb["random"] / wb["groups"])),
                        adv_groups_raw=float(np.log(wr["random"] / wr["groups"])),
                    )
                    if "grid" in wb:
                        adv_row["adv_grid"] = float(np.log(wb["random"] / wb["grid"]))
                        adv_row["adv_grid_raw"] = float(np.log(wr["random"] / wr["grid"]))
                        adv_row["grid_vs_groups"] = float(np.log(wb["groups"] / wb["grid"]))
                    repr_adv_rows.append(adv_row)

            if keep_full_preds and ln == prim:
                fp = _full_range_extrapolation(X, id_df, ood_df, folds, seed)
                if not fp.empty:
                    for k, v in ltag.items():
                        fp[k] = v
                    repr_pred_frames.append(fp)

    repr_ood_df = pd.DataFrame(repr_ood_rows)
    repr_adv_df = pd.DataFrame(repr_adv_rows)
    repr_preds_df = pd.concat(repr_pred_frames, ignore_index=True) if repr_pred_frames else pd.DataFrame()

    beh_df.to_csv(rd / "dev_behavioral_ood.csv", index=False)
    beh_weber_df.to_csv(rd / "dev_behavioral_weber.csv", index=False)
    if not beh_preds_df.empty:
        beh_preds_df.to_csv(rd / "dev_behavioral_predictions.csv", index=False)
    repr_ood_df.to_csv(rd / "dev_repr_ood.csv", index=False)
    repr_adv_df.to_csv(rd / "dev_repr_ood_advantage.csv", index=False)
    if not repr_preds_df.empty:
        repr_preds_df.to_csv(rd / "dev_repr_ood_predictions.csv", index=False)

    print(f"[ood-analyze] generalization tables in {rel(rd)}")
    return dict(
        dev_behavioral_ood=beh_df,
        dev_behavioral_weber=beh_weber_df,
        dev_behavioral_predictions=beh_preds_df,
        dev_repr_ood=repr_ood_df,
        dev_repr_ood_advantage=repr_adv_df,
        dev_repr_ood_predictions=repr_preds_df,
    )
