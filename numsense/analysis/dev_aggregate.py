from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..config import ROOT, rel
from .aggregate import holm
from .report import _md

COL = {"random": "#257de0", "groups": "#f47230", "grid": "#00b894"}
MARK = {"random": "o", "groups": "s", "grid": "^"}
COND_COL = {
    "scratch_mixed": "#6a4ce2",
    "scratch_random": "#008a17",
    "imagenet": "#222222",
    "epoch_0": "#8a8a8a",
}
INK, MUTED = "#222222", "#6b6b6b"


def one_sample_ci(values, alternative: str = "greater") -> dict:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return dict(n=0, estimate=np.nan, sd=np.nan, lo=np.nan, hi=np.nan, p=np.nan, p_opposite=np.nan)
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else np.nan
    if n < 3 or (np.isfinite(sd) and sd < 1e-12):
        return dict(n=n, estimate=mean, sd=sd, lo=np.nan, hi=np.nan, p=np.nan, p_opposite=np.nan)
    ci = stats.t.interval(0.95, n - 1, loc=mean, scale=stats.sem(v))
    p = float(stats.ttest_1samp(v, 0.0, alternative=alternative).pvalue)
    if alternative == "greater":
        p_opp = float(stats.ttest_1samp(v, 0.0, alternative="less").pvalue)
    elif alternative == "less":
        p_opp = float(stats.ttest_1samp(v, 0.0, alternative="greater").pvalue)
    else:
        p_opp = np.nan
    return dict(n=n, estimate=mean, sd=sd, lo=float(ci[0]), hi=float(ci[1]), p=p, p_opposite=p_opp)


def _read_seed_tables(seed_dirs: list[Path], fname: str) -> pd.DataFrame:
    frames = []
    for d in seed_dirs:
        p = d / fname
        if p.exists():
            df = pd.read_csv(p)
            if not df.empty:
                frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _ci(df: pd.DataFrame, group_cols, val_col: str):
    g = df.groupby(group_cols)[val_col]
    m = g.mean()
    n = g.count()
    sem = g.sem().fillna(0.0)
    tcrit = stats.t.ppf(0.975, np.maximum(n - 1, 1))
    e = np.where(n > 1, sem * tcrit, 0.0)
    return m, pd.Series(e, index=m.index)


def _style_ax(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.tick_params(axis="both", labelsize=8, colors=MUTED)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=INK)


def _final_epoch_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df[~df["is_best_val"].astype(bool)].copy()


def _paired_diff(df: pd.DataFrame, mask_a, mask_b, col: str) -> np.ndarray:
    a = df[mask_a].set_index("seed")[col]
    b = df[mask_b].set_index("seed")[col]
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return np.array([], dtype=float)
    return (a.loc[common] - b.loc[common]).to_numpy(dtype=float)


def _slope_by_seed(df: pd.DataFrame, col: str) -> np.ndarray:
    vals = []
    for _, g in df.groupby("seed"):
        g = g.sort_values("layer_idx")
        if len(g) >= 2 and g[col].notna().all():
            vals.append(float(np.polyfit(g["layer_idx"].to_numpy(float), g[col].to_numpy(float), 1)[0]))
    return np.array(vals, dtype=float)


def _build_hypotheses(tlog: pd.DataFrame, adv: pd.DataFrame, repr_df: pd.DataFrame,
                      beh: pd.DataFrame, repr_ood: pd.DataFrame, repr_ood_adv: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(hid, role, test_desc, res):
        rows.append(dict(hypothesis=hid, role=role, test=test_desc, **res))

    r_sched = _final_epoch_rows(repr_df)
    a_sched = _final_epoch_rows(adv)
    ro_sched = _final_epoch_rows(repr_ood)
    roa_sched = _final_epoch_rows(repr_ood_adv)
    b_sched = _final_epoch_rows(beh)

    if not r_sched.empty:
        mx_p = (r_sched["condition"] == "scratch_mixed") & r_sched["is_primary"].astype(bool)
        add("D1_numerosity_learning", "primary",
            "scratch_mixed avgpool: id_total_r final minus epoch 0 > 0",
            one_sample_ci(_paired_diff(r_sched, mx_p & r_sched["is_final"], mx_p & (r_sched["epoch"] == 0), "id_total_r"), "greater"))
        if "r_group_count_partial_total" in r_sched:
            add("D2_group_count_learning", "primary",
                "scratch_mixed avgpool: r_group_count_partial_total final minus epoch 0 > 0",
                one_sample_ci(_paired_diff(r_sched, mx_p & r_sched["is_final"], mx_p & (r_sched["epoch"] == 0), "r_group_count_partial_total"), "greater"))
        if "r_group_size_partial_total" in r_sched:
            add("D8_group_size_learning", "supporting",
                "scratch_mixed avgpool: r_group_size_partial_total final minus epoch 0 > 0",
                one_sample_ci(_paired_diff(r_sched, mx_p & r_sched["is_final"], mx_p & (r_sched["epoch"] == 0), "r_group_size_partial_total"), "greater"))
        if "total_cross_gs_r" in r_sched:
            add("D9_total_cross_gs", "supporting",
                "scratch_mixed avgpool: total_cross_gs_r final minus epoch 0 > 0",
                one_sample_ci(_paired_diff(r_sched, mx_p & r_sched["is_final"], mx_p & (r_sched["epoch"] == 0), "total_cross_gs_r"), "greater"))

    if not a_sched.empty and "adv_groups" in a_sched:
        mx_p = (a_sched["condition"] == "scratch_mixed") & a_sched["is_primary"].astype(bool)
        rnd_p = (a_sched["condition"] == "scratch_random") & a_sched["is_primary"].astype(bool)
        img_p = (a_sched["condition"] == "imagenet") & a_sched["is_primary"].astype(bool)
        add("D3_grouping_advantage_emergence", "primary",
            "scratch_mixed avgpool: adv_groups final minus epoch 0 > 0",
            one_sample_ci(_paired_diff(a_sched, mx_p & a_sched["is_final"], mx_p & (a_sched["epoch"] == 0), "adv_groups"), "greater"))
        add("D4_late_layer_slope", "primary",
            "scratch_mixed final: slope of adv_groups over layers > 0",
            one_sample_ci(_slope_by_seed(a_sched[(a_sched["condition"] == "scratch_mixed") & a_sched["is_final"]], "adv_groups"), "greater"))
        if rnd_p.any():
            add("D5_mixed_vs_random_advantage", "primary",
                "avgpool final: adv_groups scratch_mixed minus scratch_random != 0",
                one_sample_ci(_paired_diff(a_sched, mx_p & a_sched["is_final"], rnd_p & a_sched["is_final"], "adv_groups"), "two-sided"))
            add("D3c_random_only_emergence", "supporting",
                "scratch_random avgpool: adv_groups final minus epoch 0 > 0",
                one_sample_ci(_paired_diff(a_sched, rnd_p & a_sched["is_final"], rnd_p & (a_sched["epoch"] == 0), "adv_groups"), "greater"))
            add("D3d_random_only_final_gt0", "supporting",
                "scratch_random avgpool final: adv_groups > 0",
                one_sample_ci(a_sched.loc[rnd_p & a_sched["is_final"], "adv_groups"], "greater"))
        if img_p.any():
            add("D3b_mixed_vs_imagenet", "supporting",
                "avgpool final: adv_groups scratch_mixed minus imagenet != 0",
                one_sample_ci(_paired_diff(a_sched, mx_p & a_sched["is_final"], img_p, "adv_groups"), "two-sided"))
        if "adv_grid" in a_sched:
            add("D4b_grid_advantage_final", "supporting",
                "scratch_mixed avgpool final: adv_grid > 0",
                one_sample_ci(a_sched.loc[mx_p & a_sched["is_final"], "adv_grid"], "greater"))

    if not b_sched.empty:
        ood_m = (b_sched["split"] == "ood_test") & (b_sched["count_scope"] == "matched") & (b_sched["arrangement"] == "all")
        mx_ood = ood_m & (b_sched["condition"] == "scratch_mixed") & b_sched["is_final"]
        base_ood = ood_m & (b_sched["condition"] == "baseline_train_mean")
        if mx_ood.any() and base_ood.any():
            add("D6_behavioral_ood_vs_baseline", "primary",
                "scratch_mixed final OOD matched: baseline_train_mean MAE minus model MAE > 0",
                one_sample_ci(_paired_diff(b_sched, base_ood, mx_ood, "mae"), "greater"))
        mx_grp = (b_sched["split"] == "ood_test") & (b_sched["count_scope"] == "matched") & (b_sched["condition"] == "scratch_mixed") & b_sched["is_final"]
        if (mx_grp & (b_sched["arrangement"] == "groups")).any() and (mx_grp & (b_sched["arrangement"] == "random")).any():
            add("D7d_behavioral_ood_groups_vs_random_mae", "supporting",
                "scratch_mixed final behavioral OOD matched: random MAE minus groups MAE > 0",
                one_sample_ci(_paired_diff(b_sched, mx_grp & (b_sched["arrangement"] == "random"), mx_grp & (b_sched["arrangement"] == "groups"), "mae"), "greater"))

    if not roa_sched.empty and "adv_groups" in roa_sched:
        mx_ood_p = (roa_sched["condition"] == "scratch_mixed") & roa_sched["is_final"] & roa_sched["is_primary"].astype(bool) & (roa_sched["split"] == "ood_test")
        mx_id_p = (roa_sched["condition"] == "scratch_mixed") & roa_sched["is_final"] & roa_sched["is_primary"].astype(bool) & (roa_sched["split"] == "id_test")
        img_ood_p = (roa_sched["condition"] == "imagenet") & roa_sched["is_primary"].astype(bool) & (roa_sched["split"] == "ood_test")
        if mx_ood_p.any():
            add("D7_ood_grouping_advantage", "primary",
                "scratch_mixed avgpool final OOD: adv_groups > 0",
                one_sample_ci(roa_sched.loc[mx_ood_p, "adv_groups"], "greater"))
        if mx_ood_p.any() and mx_id_p.any():
            add("D7b_ood_minus_id_advantage", "supporting",
                "scratch_mixed avgpool final: OOD adv_groups minus ID adv_groups != 0",
                one_sample_ci(_paired_diff(roa_sched, mx_ood_p, mx_id_p, "adv_groups"), "two-sided"))
        if img_ood_p.any():
            add("D7c_imagenet_ood_advantage", "supporting",
                "imagenet avgpool OOD: adv_groups > 0",
                one_sample_ci(roa_sched.loc[img_ood_p, "adv_groups"], "greater"))

    if not ro_sched.empty:
        mx_o = (ro_sched["condition"] == "scratch_mixed") & ro_sched["is_final"] & ro_sched["is_primary"].astype(bool) & (ro_sched["split"] == "ood_test")
        if (mx_o & (ro_sched["arrangement"] == "groups")).any() and (mx_o & (ro_sched["arrangement"] == "random")).any():
            add("D7e_repr_ood_groups_vs_random_mae", "supporting",
                "scratch_mixed avgpool final OOD: random MAE minus groups MAE > 0",
                one_sample_ci(_paired_diff(ro_sched, mx_o & (ro_sched["arrangement"] == "random"), mx_o & (ro_sched["arrangement"] == "groups"), "mae"), "greater"))

    H = pd.DataFrame(rows)
    if H.empty:
        return H
    prim = H["role"] == "primary"
    H.loc[prim, "p_holm"] = holm(H.loc[prim, "p"].to_numpy())

    def _verdict(r):
        if r["role"] != "primary":
            return ""
        if not np.isfinite(r["p"]):
            return "not testable (needs 3+ seeds)"
        if r["p_holm"] < 0.05:
            return "supported"
        if np.isfinite(r.get("p_opposite", np.nan)) and r["p_opposite"] < 0.05:
            return "opposite direction"
        return "not supported"

    H["verdict"] = H.apply(_verdict, axis=1)
    return H


def _build_tidy_table(tlog: pd.DataFrame, weber: pd.DataFrame, repr_df: pd.DataFrame,
                      beh: pd.DataFrame, repr_ood: pd.DataFrame) -> pd.DataFrame:
    parts = []

    def emit(df, cond_col, ep_col, lay_val, arr_col, cr_col, metrics):
        if df.empty:
            return
        sub_cols = [c for c in metrics if c in df.columns]
        if not sub_cols:
            return
        for mc in sub_cols:
            t = pd.DataFrame(
                dict(
                    condition=df[cond_col] if cond_col in df else "unknown",
                    seed=df["seed"].astype(int),
                    checkpoint=df["tag"] if "tag" in df else df[ep_col].map(lambda e: f"ep{int(e)}"),
                    epoch=df[ep_col].astype(int) if ep_col in df else -1,
                    layer=df[lay_val] if isinstance(lay_val, str) and lay_val in df else lay_val,
                    arrangement=df[arr_col] if isinstance(arr_col, str) and arr_col in df else arr_col,
                    count_range=df[cr_col] if isinstance(cr_col, str) and cr_col in df else cr_col,
                    metric=mc,
                    value=df[mc].astype(float),
                )
            )
            parts.append(t)

    if not tlog.empty:
        tl = tlog.copy()
        tl["condition"] = tl["regime"].map(lambda r: "scratch_mixed" if r == "mixed" else "scratch_random")
        emit(tl, "condition", "epoch", "head", "train_split", "id_1_16",
             ["train_loss", "val_loss", "train_mae", "val_mae", "val_exact_acc", "val_log_r"])
    emit(weber, "condition", "epoch", "layer", "arrangement", "id_matched",
         ["weber_w", "weber_w_raw", "choice_acc", "decode_r", "b_size", "b_spacing"])
    emit(repr_df, "condition", "epoch", "layer", "factorial", "id_factorial",
         ["id_total_r", "id_total_r2", "r_total", "r_group_count", "r_group_size",
          "r_total_partial_ngroups", "r_total_partial_groupsize", "r_group_count_partial_total",
          "r_group_size_partial_total", "total_cross_gs_r", "gs_cross_total_r"])
    emit(beh, "condition", "epoch", "head", "arrangement", "split",
         ["mae", "rmse", "mean_signed_err", "rel_err", "exact_acc", "pearson_r", "log_r", "log_bias"])
    emit(repr_ood, "condition", "epoch", "layer", "arrangement", "count_range",
         ["weber_w", "weber_w_raw", "choice_acc", "mae", "rmse", "mean_signed_err", "rel_err", "exact_acc", "log_bias", "log_r"])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["condition", "seed", "checkpoint", "epoch", "layer", "arrangement", "count_range", "metric", "value"]
    )


def generate_figures(base: Path, tlog: pd.DataFrame, weber: pd.DataFrame, adv: pd.DataFrame,
                     repr_df: pd.DataFrame, beh: pd.DataFrame, beh_weber: pd.DataFrame,
                     beh_preds: pd.DataFrame, repr_ood: pd.DataFrame,
                     repr_ood_adv: pd.DataFrame, repr_preds: pd.DataFrame,
                     train_max_n: int) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fd = base / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    generated = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fd / name, dpi=200, bbox_inches="tight")
        plt.close(fig)
        generated.append(name)

    r_sched = _final_epoch_rows(repr_df)
    a_sched = _final_epoch_rows(adv)
    ro_sched = _final_epoch_rows(repr_ood)
    roa_sched = _final_epoch_rows(repr_ood_adv)
    b_sched = _final_epoch_rows(beh)
    bw_sched = _final_epoch_rows(beh_weber)
    n_seeds = int(tlog["seed"].nunique()) if not tlog.empty else (int(repr_df["seed"].nunique()) if not repr_df.empty else 0)

    if not tlog.empty:
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
        regimes = [r for r in ("mixed", "random_only") if (tlog["regime"] == r).any()]
        labels = {"mixed": "Scratch (Mixed)", "random_only": "Scratch (Random-only)"}
        cols = {"mixed": COND_COL["scratch_mixed"], "random_only": COND_COL["scratch_random"]}
        for reg in regimes:
            d = tlog[tlog["regime"] == reg]
            c = cols[reg]
            lb = labels[reg]
            for split_col, ls, suf in (("train_loss", "--", " train"), ("val_loss", "-", " val")):
                m, e = _ci(d, "epoch", split_col)
                axes[0].plot(m.index, m.values, color=c, ls=ls, lw=1.8, label=lb + suf)
                axes[0].fill_between(m.index, m.values - e.values, m.values + e.values, color=c, alpha=0.12)
            for split_col, ls, suf in (("train_mae", "--", " train"), ("val_mae", "-", " val")):
                d_mae = d[d["epoch"] >= 1]
                if d_mae.empty:
                    d_mae = d
                m, e = _ci(d_mae, "epoch", split_col)
                axes[1].plot(m.index, m.values, color=c, ls=ls, lw=1.8, label=lb + suf)
                axes[1].fill_between(m.index, m.values - e.values, m.values + e.values, color=c, alpha=0.12)
            m, e = _ci(d, "epoch", "val_exact_acc")
            axes[2].plot(m.index, m.values, color=c, ls="-", lw=1.8, label=lb + " val")
            axes[2].fill_between(m.index, m.values - e.values, m.values + e.values, color=c, alpha=0.12)
        _style_ax(axes[0], "A. Loss (log numerosity)", "epoch", "loss")
        _style_ax(axes[1], "B. Mean Absolute Error (epoch >= 1)", "epoch", "MAE (counts)")
        _style_ax(axes[2], f"C. Validation Exact Accuracy (n={n_seeds} seeds)", "epoch", "exact accuracy")
        axes[0].legend(fontsize=7, frameon=False)
        axes[2].legend(fontsize=7, frameon=False)
        save(fig, "fig1_training_dynamics.png")

    if not r_sched.empty:
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), sharey=True)
        q_specs = [
            ("id_total_r", "A. Total Numerosity (ID r)"),
            ("r_group_count_partial_total", "B. Group Count (partial r | total, cues)"),
            ("r_group_size_partial_total", "C. Group Size (partial r | total, cues)"),
        ]
        prim = r_sched[r_sched["is_primary"].astype(bool)]
        for ax, (qcol, title) in zip(axes, q_specs):
            if qcol not in prim:
                continue
            for cond, label, c, mk in (
                ("scratch_mixed", "Scratch Mixed (avgpool)", COND_COL["scratch_mixed"], "o"),
                ("scratch_random", "Scratch Random (avgpool)", COND_COL["scratch_random"], "s"),
            ):
                d = prim[prim["condition"] == cond].sort_values("epoch")
                if d.empty:
                    continue
                m, e = _ci(d, "epoch", qcol)
                ax.errorbar(m.index, m.values, yerr=e.values, color=c, marker=mk, ms=4.5, lw=1.8, capsize=2, label=label)
            img = prim[prim["condition"] == "imagenet"]
            if not img.empty and img[qcol].notna().any():
                im_m = float(img[qcol].mean())
                ax.axhline(im_m, color=COND_COL["imagenet"], ls="--", lw=1.4, label="ImageNet ResNet-50")
            ax.axhline(0.0, color=MUTED, lw=0.8)
            _style_ax(ax, title, "training epoch", "decoding correlation" if ax is axes[0] else "")
        axes[0].legend(fontsize=7, frameon=False, loc="lower right")
        save(fig, "fig2_representation_development.png")

    if not r_sched.empty:
        conds = [c for c in ("scratch_mixed", "scratch_random") if (r_sched["condition"] == c).any()]
        q_cols = [
            ("id_total_r", "Total Numerosity (ID r)"),
            ("r_group_count_partial_total", "Group Count (partial r)"),
            ("r_group_size_partial_total", "Group Size (partial r)"),
        ]
        q_cols = [(c, t) for c, t in q_cols if c in r_sched.columns]
        if conds and q_cols:
            fig, axes = plt.subplots(len(conds), len(q_cols), figsize=(4.2 * len(q_cols), 3.1 * len(conds)), squeeze=False)
            for ri, cond in enumerate(conds):
                dc = r_sched[r_sched["condition"] == cond]
                layers = dc.drop_duplicates("layer_idx").sort_values("layer_idx")["layer"].tolist()
                epochs = sorted(dc["epoch"].unique().tolist())
                for ci, (qcol, qtitle) in enumerate(q_cols):
                    ax = axes[ri][ci]
                    piv = dc.groupby(["layer_idx", "epoch"])[qcol].mean().unstack("epoch")
                    piv = piv.reindex(index=range(len(layers)), columns=epochs)
                    mat = piv.to_numpy(dtype=float)
                    vmin, vmax = (-0.5, 1.0) if "partial" in qcol else (0.0, 1.0)
                    cmap = "RdBu_r" if "partial" in qcol else "viridis"
                    im = ax.imshow(mat, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
                    ax.set_xticks(range(len(epochs)), [str(e) for e in epochs], fontsize=7)
                    ax.set_yticks(range(len(layers)), layers, fontsize=7)
                    for yi in range(mat.shape[0]):
                        for xi in range(mat.shape[1]):
                            if np.isfinite(mat[yi, xi]):
                                txt_c = "white" if (cmap == "viridis" and mat[yi, xi] < 0.45) or (cmap == "RdBu_r" and abs(mat[yi, xi]) > 0.55) else "black"
                                ax.text(xi, yi, f"{mat[yi, xi]:.2f}", ha="center", va="center", fontsize=6, color=txt_c)
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    ax.set_title(f"{cond}: {qtitle}", fontsize=8.5, color=INK, loc="left")
                    ax.set_xlabel("epoch", fontsize=8, color=INK)
                    if ci == 0:
                        ax.set_ylabel("network layer", fontsize=8, color=INK)
            save(fig, "fig3_layer_by_epoch_heatmaps.png")

    if not a_sched.empty and "adv_groups" in a_sched:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        mx = a_sched[a_sched["condition"] == "scratch_mixed"]
        if not mx.empty:
            layers = mx.drop_duplicates("layer_idx").sort_values("layer_idx")["layer"].tolist()
            avail_ep = sorted(mx["epoch"].unique().tolist())
            pick_ep = sorted(set([avail_ep[0], avail_ep[len(avail_ep) // 3], avail_ep[(2 * len(avail_ep)) // 3], avail_ep[-1]]))
            cmap = plt.cm.plasma(np.linspace(0.15, 0.85, len(pick_ep)))
            for ep, col in zip(pick_ep, cmap):
                d = mx[mx["epoch"] == ep]
                m, e = _ci(d, "layer_idx", "adv_groups")
                lbl = f"epoch {ep} (untrained)" if ep == 0 else f"epoch {ep}"
                axes[0].errorbar(m.index, m.values, yerr=e.values, color=col, marker="o", ms=4.5, lw=1.7, capsize=2, label=lbl)
            img = a_sched[a_sched["condition"] == "imagenet"]
            if not img.empty:
                m, e = _ci(img, "layer_idx", "adv_groups")
                axes[0].errorbar(m.index, m.values, yerr=e.values, color=COND_COL["imagenet"], ls="--", marker="D", ms=4.5, lw=1.7, capsize=2, label="ImageNet ResNet-50")
            axes[0].axhline(0.0, color=MUTED, lw=0.8)
            axes[0].set_xticks(range(len(layers)), layers, fontsize=8, color=MUTED)
            _style_ax(axes[0], "A. Layer-wise Grouping Advantage Over Training", "network layer", "log(w_random / w_groups)")
            axes[0].legend(fontsize=6.8, frameon=False)

        prim = a_sched[a_sched["is_primary"].astype(bool)]
        for cond, label, c, mk in (
            ("scratch_mixed", "Scratch Mixed (avgpool)", COND_COL["scratch_mixed"], "o"),
            ("scratch_random", "Scratch Random (avgpool)", COND_COL["scratch_random"], "s"),
        ):
            d = prim[prim["condition"] == cond].sort_values("epoch")
            if d.empty:
                continue
            m, e = _ci(d, "epoch", "adv_groups")
            axes[1].errorbar(m.index, m.values, yerr=e.values, color=c, marker=mk, ms=4.5, lw=1.8, capsize=2, label=label)
        img_p = prim[prim["condition"] == "imagenet"]
        if not img_p.empty:
            axes[1].axhline(float(img_p["adv_groups"].mean()), color=COND_COL["imagenet"], ls="--", lw=1.4, label="ImageNet (avgpool)")
        axes[1].axhline(0.0, color=MUTED, lw=0.8)
        _style_ax(axes[1], f"B. avgpool Grouping Advantage vs Epoch (n={n_seeds} seeds)", "training epoch", "log(w_random / w_groups)")
        axes[1].legend(fontsize=7, frameon=False)
        save(fig, "fig4_grouping_advantage_development.png")

    beh_f = beh_preds[beh_preds["is_final"].astype(bool)] if not beh_preds.empty else pd.DataFrame()
    rep_f = repr_preds[(repr_preds["is_final"].astype(bool)) | (repr_preds["condition"] == "imagenet")] if not repr_preds.empty else pd.DataFrame()
    if not beh_f.empty or not rep_f.empty:
        panels = []
        for cond, lbl in (("scratch_mixed", "Behavioral: Scratch Mixed"), ("scratch_random", "Behavioral: Scratch Random")):
            d = beh_f[beh_f["condition"] == cond]
            if not d.empty:
                panels.append((lbl, d))
        for cond, lbl in (("scratch_mixed", "avgpool Decoder: Scratch Mixed"), ("scratch_random", "avgpool Decoder: Scratch Random"), ("imagenet", "avgpool Decoder: ImageNet")):
            d = rep_f[rep_f["condition"] == cond]
            if not d.empty:
                panels.append((lbl, d))
        ncols = 3
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.6 * nrows), squeeze=False, sharex=True, sharey=True)
        for ax in axes.ravel():
            ax.axis("off")
        all_n = pd.concat([d["number"] for _, d in panels]) if panels else pd.Series([1, 30])
        max_x = float(all_n.max())
        for ax, (title, dfp) in zip(axes.ravel(), panels):
            ax.axis("on")
            for arr in ("random", "groups", "grid"):
                da = dfp[dfp["arrangement"] == arr]
                if da.empty:
                    continue
                per_seed = da.groupby(["seed", "number"])["pred_n"].mean().reset_index()
                m, e = _ci(per_seed, "number", "pred_n")
                ax.plot(m.index, m.values, color=COL[arr], marker=MARK[arr], ms=3.5, lw=1.6, label=arr)
                ax.fill_between(m.index, m.values - e.values, m.values + e.values, color=COL[arr], alpha=0.14)
            ax.plot([1, max_x], [1, max_x], color=INK, ls=":", lw=1.1, label="identity")
            ax.axvline(train_max_n + 0.5, color="#b00020", ls="--", lw=1.2, label=f"OOD boundary ({train_max_n})")
            _style_ax(ax, title, "actual numerosity", "predicted numerosity")
        axes[0][0].legend(fontsize=6.8, frameon=False, loc="upper left")
        save(fig, "fig5_numerosity_extrapolation.png")

    arr_order = ["random", "groups", "grid"]
    x_pos = np.arange(len(arr_order))
    beh_ood = b_sched[(b_sched["split"] == "ood_test") & (b_sched["count_scope"] == "matched") & (b_sched["arrangement"].isin(arr_order))] if not b_sched.empty else pd.DataFrame()
    bw_ood = bw_sched[(bw_sched["split"] == "ood_test") & (bw_sched["arrangement"].isin(arr_order))] if not bw_sched.empty else pd.DataFrame()
    ro_p = ro_sched[(ro_sched["split"] == "ood_test") & ro_sched["is_primary"].astype(bool) & ro_sched["arrangement"].isin(arr_order)] if not ro_sched.empty else pd.DataFrame()
    if not beh_ood.empty or not ro_p.empty:
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6))
        if not beh_ood.empty:
            beh_err_conds = [
                ("scratch_mixed", "Scratch Mixed", (beh_ood["condition"] == "scratch_mixed") & beh_ood["is_final"], COND_COL["scratch_mixed"]),
                ("scratch_random", "Scratch Random", (beh_ood["condition"] == "scratch_random") & beh_ood["is_final"], COND_COL["scratch_random"]),
            ]
            w_bar_err = 0.34
            for bi, (_, lbl, mb, col) in enumerate(beh_err_conds):
                sub = beh_ood[mb]
                if not sub.empty:
                    for mi, mcol in enumerate(("mae", "rel_err")):
                        vals, errs = [], []
                        for a in arr_order:
                            v = sub.loc[sub["arrangement"] == a, mcol]
                            vals.append(float(v.mean()) if len(v) else np.nan)
                            errs.append(float(stats.sem(v) * stats.t.ppf(0.975, max(len(v) - 1, 1))) if len(v) > 1 else 0.0)
                        axes[0][mi].bar(x_pos + (bi - 0.5) * w_bar_err, vals, width=w_bar_err, yerr=errs, color=col, alpha=0.88, capsize=2, label=lbl)
            beh_w_conds = [
                ("epoch_0", "Epoch 0", (bw_ood["condition"] == "scratch_mixed") & (bw_ood["epoch"] == 0) if not bw_ood.empty else pd.Series(False, index=bw_ood.index), "#8a8a8a"),
                ("scratch_mixed", "Scratch Mixed", (bw_ood["condition"] == "scratch_mixed") & bw_ood["is_final"] if not bw_ood.empty else pd.Series(False, index=bw_ood.index), COND_COL["scratch_mixed"]),
                ("scratch_random", "Scratch Random", (bw_ood["condition"] == "scratch_random") & bw_ood["is_final"] if not bw_ood.empty else pd.Series(False, index=bw_ood.index), COND_COL["scratch_random"]),
            ]
            w_bar = 0.24
            for bi, (_, lbl, mw, col) in enumerate(beh_w_conds):
                sub_w = bw_ood[mw] if not bw_ood.empty else pd.DataFrame()
                if not sub_w.empty:
                    vals, errs = [], []
                    for a in arr_order:
                        v = sub_w.loc[sub_w["arrangement"] == a, "weber_w"]
                        vals.append(float(v.mean()) if len(v) else np.nan)
                        errs.append(float(stats.sem(v) * stats.t.ppf(0.975, max(len(v) - 1, 1))) if len(v) > 1 else 0.0)
                    axes[0][2].bar(x_pos + (bi - 1) * w_bar, vals, width=w_bar, yerr=errs, color=col, alpha=0.88, capsize=2, label=lbl)

            base_b = b_sched[(b_sched["split"] == "ood_test") & (b_sched["count_scope"] == "matched") & (b_sched["condition"] == "baseline_train_mean")]
            if not base_b.empty:
                axes[0][0].axhline(float(base_b["mae"].mean()), color="#b00020", ls="--", lw=1.1, label="Train-mean baseline")
                axes[0][1].axhline(float(base_b["rel_err"].mean()), color="#b00020", ls="--", lw=1.1, label="Train-mean baseline")

        for ax, ttl, yl in (
            (axes[0][0], "A. Behavioral OOD MAE (18-30)", "MAE (counts)"),
            (axes[0][1], "B. Behavioral OOD Relative Error", "mean |err| / n"),
            (axes[0][2], "C. Behavioral OOD Weber w", "Weber fraction w"),
        ):
            ax.set_xticks(x_pos, arr_order, fontsize=8, color=MUTED)
            _style_ax(ax, ttl, "", yl)
        if not beh_ood.empty:
            axes[0][0].legend(fontsize=6.5, frameon=False)
            axes[0][2].legend(fontsize=6.5, frameon=False)

        if not ro_p.empty:
            rep_conds = [
                ("Epoch 0", (ro_p["condition"] == "scratch_mixed") & (ro_p["epoch"] == 0), "#8a8a8a"),
                ("ImageNet", ro_p["condition"] == "imagenet", COND_COL["imagenet"]),
                ("Scratch Mixed", (ro_p["condition"] == "scratch_mixed") & ro_p["is_final"], COND_COL["scratch_mixed"]),
                ("Scratch Random", (ro_p["condition"] == "scratch_random") & ro_p["is_final"], COND_COL["scratch_random"]),
            ]
            w_bar2 = 0.19
            for bi, (lbl, msk, col) in enumerate(rep_conds):
                sub = ro_p[msk]
                if sub.empty:
                    continue
                for mi, mcol in enumerate(("mae", "rel_err", "weber_w")):
                    vals, errs = [], []
                    for a in arr_order:
                        v = sub.loc[sub["arrangement"] == a, mcol]
                        vals.append(float(v.mean()) if len(v) else np.nan)
                        errs.append(float(stats.sem(v) * stats.t.ppf(0.975, max(len(v) - 1, 1))) if len(v) > 1 else 0.0)
                    axes[1][mi].bar(x_pos + (bi - 1.5) * w_bar2, vals, width=w_bar2, yerr=errs, color=col, alpha=0.88, capsize=2, label=lbl)
        for ax, ttl, yl in (
            (axes[1][0], "D. avgpool Decoder OOD MAE", "MAE (counts)"),
            (axes[1][1], "E. avgpool Decoder OOD Rel. Error", "mean |err| / n"),
            (axes[1][2], "F. avgpool Decoder OOD Weber w", "Weber fraction w"),
        ):
            ax.set_xticks(x_pos, arr_order, fontsize=8, color=MUTED)
            _style_ax(ax, ttl, "arrangement", yl)
        if not ro_p.empty:
            axes[1][0].legend(fontsize=6.5, frameon=False)
        save(fig, "fig6_ood_performance.png")

    if not roa_sched.empty and "adv_groups" in roa_sched:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        p_all = roa_sched[roa_sched["is_primary"].astype(bool)]
        c_specs = [
            ("Epoch 0", (p_all["condition"] == "scratch_mixed") & (p_all["epoch"] == 0)),
            ("ImageNet", p_all["condition"] == "imagenet"),
            ("Scratch Mixed", (p_all["condition"] == "scratch_mixed") & p_all["is_final"]),
            ("Scratch Random", (p_all["condition"] == "scratch_random") & p_all["is_final"]),
        ]
        c_specs = [(lbl, msk) for lbl, msk in c_specs if msk.any()]
        cx = np.arange(len(c_specs))
        for si, (sp, lbl_sp, col_sp) in enumerate((("id_test", "In-distribution (1-16)", "#257de0"), ("ood_test", "Out-of-distribution (18-30)", "#f47230"))):
            vals, errs = [], []
            for _, msk in c_specs:
                v = p_all.loc[msk & (p_all["split"] == sp), "adv_groups"]
                vals.append(float(v.mean()) if len(v) else np.nan)
                errs.append(float(stats.sem(v) * stats.t.ppf(0.975, max(len(v) - 1, 1))) if len(v) > 1 else 0.0)
            axes[0].bar(cx + (si - 0.5) * 0.34, vals, width=0.34, yerr=errs, color=col_sp, alpha=0.88, capsize=2, label=lbl_sp)
        axes[0].axhline(0.0, color=MUTED, lw=0.8)
        axes[0].set_xticks(cx, [c[0] for c in c_specs], fontsize=8, color=MUTED)
        _style_ax(axes[0], f"A. ID vs OOD Grouping Advantage at avgpool (n={n_seeds} seeds)", "", "log(w_random / w_groups)")
        axes[0].legend(fontsize=7, frameon=False)

        layers = roa_sched.drop_duplicates("layer_idx").sort_values("layer_idx")["layer"].tolist()
        for cond, lbl_c, col_c in (("scratch_mixed", "Scratch Mixed", COND_COL["scratch_mixed"]), ("imagenet", "ImageNet", COND_COL["imagenet"])):
            sub_c = roa_sched[(roa_sched["condition"] == cond) & (roa_sched["is_final"] | (roa_sched["condition"] == "imagenet"))]
            for sp, ls, tag_sp in (("id_test", "-", " ID"), ("ood_test", "--", " OOD")):
                d = sub_c[sub_c["split"] == sp]
                if d.empty:
                    continue
                m, e = _ci(d, "layer_idx", "adv_groups")
                axes[1].errorbar(m.index, m.values, yerr=e.values, color=col_c, ls=ls, marker="o", ms=4, lw=1.7, capsize=2, label=lbl_c + tag_sp)
        axes[1].axhline(0.0, color=MUTED, lw=0.8)
        axes[1].set_xticks(range(len(layers)), layers, fontsize=8, color=MUTED)
        _style_ax(axes[1], "B. Layer-wise ID vs OOD Grouping Advantage", "network layer", "log(w_random / w_groups)")
        axes[1].legend(fontsize=7, frameon=False)
        save(fig, "fig7_id_vs_ood_grouping_advantage.png")

    return generated


def aggregate_developmental(cfg: dict) -> pd.DataFrame:
    base = ROOT / "results" / cfg["base_run_name"]
    seed_dirs = sorted(p for p in base.glob("seed*") if p.is_dir())
    if not seed_dirs:
        raise SystemExit(f"No seed* directories in {rel(base)}")

    tlog_parts = [d for d in (_read_seed_tables(seed_dirs, "training_log_mixed.csv"),
                              _read_seed_tables(seed_dirs, "training_log_random_only.csv")) if not d.empty]
    tlog = pd.concat(tlog_parts, ignore_index=True) if tlog_parts else pd.DataFrame()
    weber = _read_seed_tables(seed_dirs, "dev_weber.csv")
    adv = _read_seed_tables(seed_dirs, "dev_advantage.csv")
    repr_df = _read_seed_tables(seed_dirs, "dev_representations.csv")
    beh = _read_seed_tables(seed_dirs, "dev_behavioral_ood.csv")
    beh_weber = _read_seed_tables(seed_dirs, "dev_behavioral_weber.csv")
    beh_preds = _read_seed_tables(seed_dirs, "dev_behavioral_predictions.csv")
    repr_ood = _read_seed_tables(seed_dirs, "dev_repr_ood.csv")
    repr_ood_adv = _read_seed_tables(seed_dirs, "dev_repr_ood_advantage.csv")
    repr_preds = _read_seed_tables(seed_dirs, "dev_repr_ood_predictions.csv")

    if not tlog.empty:
        tlog.to_csv(base / "training_log.csv", index=False)
    for name, df in (
        ("dev_weber", weber),
        ("dev_advantage", adv),
        ("dev_representations", repr_df),
        ("dev_behavioral_ood", beh),
        ("dev_behavioral_weber", beh_weber),
        ("dev_repr_ood", repr_ood),
        ("dev_repr_ood_advantage", repr_ood_adv),
    ):
        if not df.empty:
            df.to_csv(base / f"{name}.csv", index=False)

    tidy = _build_tidy_table(tlog, weber, repr_df, beh, repr_ood)
    tidy.to_csv(base / "results_tidy.csv", index=False)

    if not weber.empty:
        ws = weber.groupby(["condition", "tag", "epoch", "is_best_val", "is_final", "layer_idx", "layer", "is_primary", "arrangement"]).agg(
            w_mean=("weber_w", "mean"), w_sd=("weber_w", "std"), w_raw_mean=("weber_w_raw", "mean"),
            choice_acc=("choice_acc", "mean"), decode_r=("decode_r", "mean"),
            seeds_at_bound=("at_bound", "sum"), seeds=("seed", "nunique"),
        ).reset_index()
        ws.to_csv(base / "weber_summary.csv", index=False)
    else:
        ws = pd.DataFrame()

    if not repr_ood.empty:
        ros = repr_ood.groupby(["condition", "tag", "epoch", "is_best_val", "is_final", "layer_idx", "layer", "is_primary", "split", "arrangement"]).agg(
            w_mean=("weber_w", "mean"), w_raw_mean=("weber_w_raw", "mean"),
            mae=("mae", "mean"), rmse=("rmse", "mean"), mean_signed_err=("mean_signed_err", "mean"),
            rel_err=("rel_err", "mean"), exact_acc=("exact_acc", "mean"),
            log_bias=("log_bias", "mean"), log_r=("log_r", "mean"),
            seeds_at_bound=("at_bound", "sum"), seeds=("seed", "nunique"),
        ).reset_index()
        ros.to_csv(base / "repr_ood_summary.csv", index=False)
    else:
        ros = pd.DataFrame()

    if not beh.empty:
        bs = beh.groupby(["condition", "tag", "epoch", "is_best_val", "is_final", "split", "count_scope", "arrangement"]).agg(
            mae=("mae", "mean"), rmse=("rmse", "mean"), mean_signed_err=("mean_signed_err", "mean"),
            rel_err=("rel_err", "mean"), exact_acc=("exact_acc", "mean"),
            log_bias=("log_bias", "mean"), pearson_r=("pearson_r", "mean"),
            log_r=("log_r", "mean"), seeds=("seed", "nunique"),
        ).reset_index()
        bs.to_csv(base / "behavioral_summary.csv", index=False)
    else:
        bs = pd.DataFrame()

    H = _build_hypotheses(tlog, adv, repr_df, beh, repr_ood, repr_ood_adv)
    H.to_csv(base / "hypotheses.csv", index=False)

    train_max_n = max(int(x) for x in cfg["developmental"]["train_numbers"])
    figs = generate_figures(base, tlog, weber, adv, repr_df, beh, beh_weber, beh_preds,
                            repr_ood, repr_ood_adv, repr_preds, train_max_n)

    want = int(cfg.get("n_seeds") or len(seed_dirs))
    found = len(seed_dirs)
    md = [
        f"# Developmental & OOD Generalization Results: `{cfg['base_run_name']}`\n",
        f"Replicates found: **{found} of {want}** seeds. Training count range: `1..{train_max_n}` (in-distribution); "
        f"unseen OOD count range: `{min(cfg['developmental']['ood_numbers'])}..{max(cfg['developmental']['ood_numbers'])}`.\n",
        "## Hypothesis Tests (seed as replication unit)\n",
        _md(H, ["hypothesis", "role", "test", "n", "estimate", "sd", "lo", "hi", "p", "p_holm", "verdict"], "{:.4f}"),
    ]
    if not ws.empty:
        ws_p = ws[ws["is_primary"].astype(bool) & (ws["is_final"].astype(bool) | (ws["epoch"] == 0) | (ws["condition"] == "imagenet"))]
        md += [
            "## In-Distribution Weber Fractions (`avgpool`)\n",
            _md(ws_p, ["condition", "tag", "epoch", "arrangement", "w_mean", "w_raw_mean", "choice_acc", "decode_r", "seeds_at_bound", "seeds"], "{:.3f}"),
        ]
    if not bs.empty:
        bs_f = bs[(bs["count_scope"] == "matched") & (bs["is_final"].astype(bool) | (bs["condition"] == "baseline_train_mean"))]
        md += [
            "## Behavioral Regression Generalization (matched counts)\n",
            _md(bs_f, ["condition", "split", "arrangement", "mae", "rmse", "mean_signed_err", "rel_err", "exact_acc", "pearson_r", "log_bias", "seeds"], "{:.3f}"),
        ]
    if not ros.empty:
        ros_p = ros[ros["is_primary"].astype(bool) & (ros["is_final"].astype(bool) | (ros["epoch"] == 0) | (ros["condition"] == "imagenet"))]
        md += [
            "## Representational Generalization (`avgpool`, ID-fitted frozen decoder)\n",
            _md(ros_p, ["condition", "tag", "split", "arrangement", "w_mean", "mae", "mean_signed_err", "rel_err", "log_bias", "log_r", "seeds_at_bound", "seeds"], "{:.3f}"),
        ]
    md += ["## Figures\n"] + [f"![{f}](figures/{f})\n" for f in figs]
    (base / "summary.md").write_text("\n".join(md), encoding="utf-8")

    print(H[["hypothesis", "role", "n", "estimate", "p", "p_holm", "verdict"]].to_string(index=False))
    print(f"[dev-aggregate] wrote {len(figs)} figures + summary -> {rel(base / 'summary.md')}")
    return H
