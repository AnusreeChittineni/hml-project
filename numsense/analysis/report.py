"""Figures and a markdown summary for one run."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import run_dir


def _md(df: pd.DataFrame, cols: list[str], floatfmt="{:.2f}", max_rows=200) -> str:
    cols = [c for c in cols if c in df.columns]
    if df.empty or not cols:
        return "_(no rows)_\n"
    d = df[cols].head(max_rows)
    fmt = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v) else ("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _last_layer(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "layer_idx" not in df:
        return df
    d = df[df["layer_idx"] >= 0]
    return d[d["layer_idx"] == d.groupby("model")["layer_idx"].transform("max")]


def write_report(cfg, man, dfs, simmats):
    rd = run_dir(cfg)
    fig_dir = rd / "figures"
    fig_dir.mkdir(exist_ok=True)
    eff, cross, probes = dfs["effects"], dfs["crossformat"], dfs["probes"]

    # Fig 1: distance-effect strength across depth, per model, per unit
    if not eff.empty:
        e = eff[(eff["layer_idx"] >= 0) & ((eff["range"] == "all") if "range" in eff else True)]
        models = list(e["model"].unique())
        fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), sharey=True, squeeze=False)
        for ax, mk in zip(axes[0], models):
            for u, g in e[e["model"] == mk].groupby("unit"):
                ax.plot(g["depth"], -g["distance_rho"], marker="o", ms=3, label=u)
            ax.set_title(mk, fontsize=9)
            ax.set_xlabel("relative depth")
            ax.axhline(0, color="grey", lw=0.5)
        axes[0][0].set_ylabel("distance effect (−Spearman ρ)")
        axes[0][-1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        fig.savefig(fig_dir / "distance_effect_by_layer.png", dpi=130)
        plt.close(fig)

    # Fig 2: similarity matrices at the last layer
    for mk in sorted({k for k, _ in simmats}):
        items = [(u, v) for (k, u), v in simmats.items() if k == mk]
        c = min(5, len(items))
        r = int(np.ceil(len(items) / c))
        fig, axes = plt.subplots(r, c, figsize=(2.6 * c, 2.6 * r), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (u, (ns, S)) in zip(axes.ravel(), items):
            ax.imshow(S, cmap="viridis")
            ax.set_xticks(range(len(ns)), [str(int(n)) for n in ns], fontsize=5)
            ax.set_yticks(range(len(ns)), [str(int(n)) for n in ns], fontsize=5)
            ax.set_title(u, fontsize=7)
            ax.axis("on")
        fig.suptitle(f"{mk}: last-layer cosine similarity", fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / f"simmats_{mk}.png", dpi=130)
        plt.close(fig)

    # Fig 3: number lines at the last layer
    last = _last_layer(eff)
    if not last.empty and "mnl_coords" in last:
        lf = last[last["range"] == "all"] if "range" in last else last
        models = list(lf["model"].unique())
        fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.4), squeeze=False)
        for ax, mk in zip(axes[0], models):
            for _, row in lf[lf["model"] == mk].dropna(subset=["mnl_coords"]).iterrows():
                pts = [p.split(":") for p in row["mnl_coords"].split(";")]
                ax.plot([float(a) for a, _ in pts], [float(b) for _, b in pts], marker="o", ms=3, label=row["unit"])
            ax.set_title(mk, fontsize=9)
            ax.set_xlabel("numerosity")
        axes[0][0].set_ylabel("1-D MDS position (normalised)")
        axes[0][-1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        fig.savefig(fig_dir / "number_lines.png", dpi=130)
        plt.close(fig)

    # Fig 4: cross-format RSA heatmap (last layer)
    cl = _last_layer(cross)
    for mk, g in (cl.groupby("model") if not cl.empty else []):
        us = sorted(set(g["unit_a"]) | set(g["unit_b"]))
        Mx = np.full((len(us), len(us)), np.nan)
        for _, r in g.iterrows():
            i, j = us.index(r["unit_a"]), us.index(r["unit_b"])
            Mx[i, j] = Mx[j, i] = r["rsa_rho"]
        fig, ax = plt.subplots(figsize=(0.45 * len(us) + 3, 0.45 * len(us) + 2.5))
        im = ax.imshow(Mx, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(us)), us, rotation=70, fontsize=6, ha="right")
        ax.set_yticks(range(len(us)), us, fontsize=6)
        fig.colorbar(im, ax=ax, label="RSA ρ (number RDMs)")
        ax.set_title(f"{mk}: shared number structure across units", fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / f"crossformat_rsa_{mk}.png", dpi=130)
        plt.close(fig)

    # Fig 5: scene masking: symbol share by depth
    sc = dfs["scenes"]
    if not sc.empty and "symbol_share" in sc:
        s = sc[(sc["analysis"] == "masking") & (sc["condition"] == "incongruent")]
        if not s.empty:
            fig, ax = plt.subplots(figsize=(5, 3.4))
            for mk, g in s.groupby("model"):
                ax.plot(g["depth"], g["symbol_share"], marker="o", ms=3, label=mk)
            ax.axhline(0.5, color="grey", lw=0.5)
            ax.set_xlabel("relative depth")
            ax.set_ylabel("symbol share of scene change")
            ax.legend(fontsize=6)
            fig.tight_layout()
            fig.savefig(fig_dir / "scene_symbol_share.png", dpi=130)
            plt.close(fig)

    # Fig 6/7: structure -> precision (Weber w) and bias, by depth, per model
    gw, gt = dfs.get("grouping_weber", pd.DataFrame()), dfs.get("grouping_transfer", pd.DataFrame())
    for name, df_, col, ylab in (("grouping_weber", gw, "weber_w", "model Weber fraction w (lower = sharper)"),
                                 ("grouping_bias", gt, "log_bias", "log(estimate / true), readout trained on random")):
        if df_.empty:
            continue
        items = sorted(df_["item"].unique())
        models = list(df_["model"].unique())
        fig, axes = plt.subplots(len(items), len(models), figsize=(3.3 * len(models), 2.8 * len(items)), squeeze=False, sharey="row")
        for i, it in enumerate(items):
            for j, mk in enumerate(models):
                ax = axes[i][j]
                for arr, g in df_[(df_["item"] == it) & (df_["model"] == mk)].groupby("arrangement"):
                    ax.plot(g["depth"], g[col], marker="o", ms=3, label=arr)
                ax.set_title(f"{mk}\n{it}", fontsize=7)
                ax.tick_params(labelsize=6)
            axes[i][0].set_ylabel(ylab, fontsize=7)
        axes[0][-1].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}.png", dpi=130)
        plt.close(fig)

    # ---- markdown
    last_all = last[last["range"] == "all"] if "range" in last else last
    last_19 = last[last["range"] == "1-9"] if "range" in last else last.iloc[:0]
    md = [f"# Results: `{cfg['run_name']}`\n",
          f"{len(man)} images · units: {', '.join(sorted(man['unit'].unique()))}\n",
          "Signs: distance_rho < 0, ratio_rho > 0 and size_slope > 0 are human-like. "
          "Cross-unit: rsa_rho, decode_rho > 0 and cross_dist_rho < 0 mean a shared number code (check the *_p columns).\n",
          "## Structure → precision: model Weber fraction by arrangement (last layer)\n",
          "Matched counts only. Structure helps if w(groups/grid) < w(random).\n",
          _md(_last_layer(gw), ["model", "item", "arrangement", "n_pairs", "mean_pair_acc", "weber_w", "w_at_bound"], "{:.3f}"),
          "## Structure → bias: readout trained on random arrays (last layer)\n",
          _md(_last_layer(gt), ["model", "item", "arrangement", "n", "log_bias", "exact_acc", "mae", "rho"], "{:.3f}"),
          "## Units: total vs group size (factorial set, last layer)\n",
          _md(_last_layer(dfs.get("grouping_units", pd.DataFrame())),
              ["model", "item", "n_units", "frac_total", "frac_group_size", "frac_interaction", "frac_total_only",
               "frac_group_only", "decode_total_acc", "decode_group_size_acc", "rho_n_groups",
               "total_transfer_across_group_size"]),
          "## Generative VLM: plain vs count-by-groups prompt\n",
          _md(dfs.get("vlm", pd.DataFrame()), ["model", "item", "arrangement", "prompt", "n", "parsed", "exact_acc", "mae", "tol2_acc"]),
          "## CLIP zero-shot counting by arrangement\n",
          _md(dfs.get("zeroshot_arrangement", pd.DataFrame()), ["model", "item", "arrangement", "n", "exact_acc", "mae", "log_bias"]),
          "## Number line, counts 1-9 (last layer): is the displaced '2' CNN-specific?\n",
          _md(last_19, ["model", "unit", "n_numbers", "distance_rho", "ratio_rho", "mnl_rho", "mnl_compression", "mnl_out_of_place"]),
          "## Similarity effects and number line, full range (last layer)\n",
          _md(last_all, ["model", "unit", "n_numbers", "distance_rho", "distance_r2", "size_slope", "ratio_rho", "ratio_r2",
                         "mnl_rho", "mnl_compression", "mnl_out_of_place"]),
          "## CLIP text encoder number lines\n",
          _md(eff[eff["layer"] == "text_encoder"] if not eff.empty else eff,
              ["model", "unit", "distance_rho", "ratio_rho", "mnl_rho", "mnl_out_of_place"]),
          "## Shared number structure across units: arrangements, item types, photos (last layer)\n",
          _md(cl,
              ["model", "unit_a", "unit_b", "rsa_rho", "rsa_p", "diag_advantage", "diag_advantage_p", "cross_dist_rho", "cross_dist_p",
               "decode_rho", "decode_null", "decode_p", "mnl_align"]),
          "## Cross-modal (CLIP image sets vs text numbers)\n",
          _md(dfs["crossmodal"], ["model", "unit", "text", "diag_advantage", "diag_advantage_p", "cross_dist_rho", "match_acc"]),
          "## Number vs. non-numerical cues (partial RSA, last layer)\n",
          _md(_last_layer(dfs["confounds"]), ["model", "unit", "cues_used", "partial_number", "partial_total_area",
                                             "partial_hull_area", "partial_density", "partial_mean_item_area"]),
          "## Linear-probe counting (last layer)\n",
          _md(_last_layer(probes), ["model", "unit", "n_images", "probe_r2", "exact_acc", "mae", "tol2_acc", "weber_w"]),
          "## CLIP zero-shot counting\n",
          _md(dfs["zeroshot"], ["model", "unit", "n", "exact_acc", "mae", "tol2_acc"]),
          "## Scenes (last layer)\n",
          _md(_last_layer(sc), ["model", "analysis", "condition", "probe", "rho_set", "rho_symbol", "rho_target",
                                "rho_distractor", "rho_total", "symbol_share"]),
          "## CLIP zero-shot on scenes\n",
          _md(dfs["zeroshot_scenes"], ["model", "condition", "n", "says_set", "says_symbol", "says_total"]),
          "## Internal structure vs. behaviour (Spearman across layers × units)\n",
          _md(dfs["behavior_link"], list(dfs["behavior_link"].columns) if not dfs["behavior_link"].empty else []),
          "## Figures\n"]
    md += [f"![{p.stem}](figures/{p.name})\n" for p in sorted(fig_dir.glob("*.png"))]
    (rd / "report.md").write_text("\n".join(md), encoding="utf-8")
