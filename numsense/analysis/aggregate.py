"""Hypothesis tests across replicates (`python -m numsense aggregate`).

The unit of analysis is the seed: each one has new stimuli, new CV splits and a new untrained network.
The pretrained network is the same in all of them, so the tests generalise over stimuli, not networks.
Grouping advantage = log(w_random / w_structured); > 0 means the structured arrays are more precise.

The confirmatory tests use `analysis.primary_model` (ResNet-50). Any other models in the run are compared in
an exploratory table (models.csv), Holm-corrected across models within each test.

Writes results/<run>/: hypotheses.csv, advantage.csv (per seed), weber_summary.csv, models.csv, figures/, summary.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..config import ROOT, rel

BASE = "random"


def one_sample(v) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3 or v.std() < 1e-12:
        return dict(n=len(v), estimate=float(v.mean()) if len(v) else np.nan, lo=np.nan, hi=np.nan, p=np.nan, p_opposite=np.nan)
    ci = stats.t.interval(0.95, len(v) - 1, v.mean(), stats.sem(v))
    return dict(n=len(v), estimate=float(v.mean()), lo=float(ci[0]), hi=float(ci[1]),
                p=float(stats.ttest_1samp(v, 0, alternative="greater").pvalue),
                p_opposite=float(stats.ttest_1samp(v, 0, alternative="less").pvalue))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    out, ok = np.full(len(p), np.nan), np.flatnonzero(np.isfinite(p))
    run = 0.0
    for r, i in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, min(1.0, p[i] * (len(ok) - r)))
        out[i] = run
    return out


def _read(dirs, stem) -> pd.DataFrame:
    """<stem>.csv plus the per-model <stem>__<model>.csv of parallel runs; later files win on duplicates."""
    frames = [pd.read_csv(f) for d in dirs for f in [d / f"{stem}.csv", *sorted(d.glob(f"{stem}__*.csv"))] if f.exists()]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates([c for c in ("seed", "model", "item", "layer", "arrangement") if c in df], keep="last")


def _annotate(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """depth: layer position from 0 (first readout) to 1 (last); is_primary: the layer H1 is tested at."""
    from ..models.registry import model_key
    from .groupitizing import primary_layer

    if df.empty:
        return df
    df = df.reset_index(drop=True).copy()
    ms = {model_key(m): m for m in cfg["models"]}
    df["depth"] = df["layer_idx"] / df.groupby("model")["layer_idx"].transform("max").clip(lower=1)
    prim = {k: primary_layer(cfg, g.drop_duplicates("layer_idx").sort_values("layer_idx")["layer"].tolist(), ms.get(k))
            for k, g in df.groupby("model")}
    df["is_primary"] = df["layer"] == df["model"].map(prim)
    return df


def model_info(cfg: dict) -> dict:
    """key -> label, group (figure panel), baseline (its untrained counterpart), untrained."""
    from ..models.registry import model_key

    keys = [model_key(m) for m in cfg["models"]]
    out = {}
    for m, k in zip(cfg["models"], keys):
        base = m.get("baseline") or (m["name"] + "__untrained")
        out[k] = dict(label=m.get("label") or (("untrained " if m.get("untrained") else "") + m["name"]),
                      group=m.get("group", ""), untrained=bool(m.get("untrained")),
                      baseline=base if base in keys and not m.get("untrained") else None)
    return out


def advantages(w: pd.DataFrame, col="weber_w") -> pd.DataFrame:
    idx = ["seed", "model", "untrained", "item", "layer", "layer_idx", "depth", "is_primary"]
    p = w.pivot_table(index=idx, columns="arrangement", values=col).reset_index()
    p["adv_groups"] = np.log(p[BASE] / p["groups"])
    p["adv_grid"] = np.log(p[BASE] / p["grid"])
    p["grid_vs_groups"] = np.log(p["groups"] / p["grid"])
    return p


def _slope(d, col, x="layer_idx"):
    """Change per layer step (x = depth: change from first to last layer), one value per seed."""
    return d.groupby("seed").apply(lambda g: np.polyfit(g[x], g[col], 1)[0], include_groups=False)


def _center(g, col, x="layer_idx"):
    """Mean layer position weighted by decodability (negative scores count as zero)."""
    s = g[col].clip(lower=0)
    return float((s * g[x]).sum() / s.sum()) if s.sum() > 0 else np.nan


def _depth_diff(d, x="layer_idx"):
    """Per seed: decoding depth of group count minus that of the total."""
    return d.groupby("seed").apply(lambda g: _center(g, "r_group_count", x) - _center(g, "r_total", x), include_groups=False)


def aggregate(cfg: dict) -> pd.DataFrame:
    from pathlib import Path

    base = ROOT / "results" / cfg["base_run_name"]
    base.mkdir(parents=True, exist_ok=True)
    acfg = cfg["analysis"]
    merge_runs = cfg.get("merge_runs") or []
    if merge_runs:
        seed_dirs = [p for r in merge_runs for p in sorted((ROOT / "results" / r).glob("seed*")) if p.is_dir()]
    else:
        seed_dirs = sorted(p for p in base.glob("seed*") if p.is_dir())
    w = _annotate(_read(seed_dirs, "core_weber"), cfg)
    if w.empty:
        raise SystemExit(f"no seed*/core_weber*.csv in {rel(base)}: run the replicates first")
    gc = _annotate(_read(seed_dirs, "core_groupcount"), cfg)
    info = model_info(cfg)
    pm = acfg.get("primary_model", "resnet50")
    pb = (info.get(pm) or {}).get("baseline") or pm + "__untrained"
    want = int(cfg.get("n_seeds") or 0)
    for k, g in w.groupby("model"):
        if g["seed"].nunique() != want:
            print(f"[aggregate] WARNING: {k}: {g['seed'].nunique()} of {want} seeds found: {sorted(g['seed'].unique().tolist())}")

    adv, raw = advantages(w), advantages(w, "weber_w_raw")
    ws = w.groupby(["model", "item", "layer_idx", "layer", "depth", "is_primary", "arrangement"]).agg(
        w_mean=("weber_w", "mean"), w_sd=("weber_w", "std"), w_raw_mean=("weber_w_raw", "mean"),
        choice_acc=("choice_acc", "mean"), decode_r=("decode_r", "mean"), b_size=("b_size", "mean"),
        b_spacing=("b_spacing", "mean"), seeds_at_bound=("at_bound", "sum"), seeds=("seed", "nunique")).reset_index()
    adv.to_csv(base / "advantage.csv", index=False)
    ws.to_csv(base / "weber_summary.csv", index=False)

    if pm not in set(w["model"]):
        if not acfg.get("allow_missing_primary", False):
            raise SystemExit(f"primary model {pm} has no results in {rel(base)}")
        ph_runs = [acfg.get("photos_run", "photos")] + list(acfg.get("extra_photos_runs") or [])
        ph = _read([ROOT / "results" / r for r in ph_runs], "core_photo_test")
        M = compare_models(cfg, info, adv, gc, ph, pm)
        if M is not None:
            M.to_csv(base / "models.csv", index=False)
        print(f"[aggregate] {rel(base)} saved (primary model {pm} absent; confirmatory H1-H3 skipped)")
        return pd.DataFrame()

    n_seeds = w.loc[w["model"] == pm, "seed"].nunique()
    trained = adv[adv["model"] == pm]
    layer = trained.loc[trained["is_primary"], "layer"].iloc[0]
    at = lambda d, item: d[(d["item"] == item) & d["is_primary"]].sort_values("seed").set_index("seed")
    main = at(trained, "dots")
    rows = []

    def add(hyp, role, test, r):
        rows.append(dict(hypothesis=hyp, role=role, test=test, **r))

    add("H1", "confirmatory", f"dots, {layer}: log(w_random / w_groups) > 0", one_sample(main["adv_groups"]))
    # H1b: grid <= grouped < random. Intersection test of the two strict parts; <= is checked separately.
    g1, g2, g3 = (one_sample(main[c]) for c in ("adv_groups", "adv_grid", "grid_vs_groups"))
    both = g1 if np.nan_to_num(g1["p"], nan=1) >= np.nan_to_num(g2["p"], nan=1) else g2
    add("H1b", "confirmatory", f"dots, {layer}: grouped AND grid < random (weaker of the two shown)", both)
    add("H1b", "ordering", f"dots, {layer}: log(w_groups / w_grid); H1b fails if reliably < 0", g3)
    td = trained[trained["item"] == "dots"]
    gd = gc[(gc["model"] == pm) & (gc["item"] == "dots")]
    depth = _depth_diff(gd)
    add("H2a", "confirmatory", "dots: mean decoding depth, group count minus total (layers) > 0", one_sample(depth))
    # Robustness: the first layer cannot see groups at all, which alone shifts the centre. Drop it, and run
    # the same test on the untrained network, so the depth effect is not credited to training by default.
    add("H2a", "sensitivity", "dots: H2a without the first layer", one_sample(_depth_diff(gd[gd["layer_idx"] > 0])))
    gu = gc[(gc["model"] == pb) & (gc["item"] == "dots")]
    if not gu.empty:
        du = _depth_diff(gu)
        add("H2a", "supporting", "untrained, dots: mean decoding depth, group count minus total > 0", one_sample(du))
        add("H2a", "supporting", "dots: decoding-depth difference, pretrained minus untrained > 0",
            one_sample((depth - du).dropna()))
    add("H2b", "confirmatory", "dots: slope of grouping advantage over layers > 0", one_sample(_slope(td, "adv_groups")))
    ph_runs = [acfg.get("photos_run", "photos")] + list(acfg.get("extra_photos_runs") or [])
    ph_dirs = [ROOT / "results" / r for r in ph_runs]
    ph = _read(ph_dirs, "core_photo_test")
    if not ph.empty and (ph["model"] == pm).any():
        r = ph[ph["model"] == pm].iloc[0]
        add("H3", "confirmatory", f"photos, {r['layer']}: log(w_scattered / w_grouped) > 0, permutation test",
            dict(n=int(r["n_per_layout"]), estimate=r["advantage"], lo=np.nan, hi=np.nan, p=r["p_greater"], p_opposite=r["p_less"]))
    else:
        print(f"[aggregate] no photo run in {rel(ph_dirs[0])}: H3 left out")
    if (trained["item"] == "clipart").any():
        ca = at(trained, "clipart")
        add("H3", "supporting", f"clip art, {layer}: log(w_random / w_groups) > 0", one_sample(ca["adv_groups"]))
    unt = adv[adv["model"] == pb]
    if not unt.empty:
        u = at(unt, "dots")
        add("baseline", "supporting", f"untrained, dots, {layer}: log(w_random / w_groups) > 0", one_sample(u["adv_groups"]))
        add("baseline", "supporting", f"dots, {layer}: advantage pretrained minus untrained > 0",
            one_sample((main["adv_groups"] - u["adv_groups"]).dropna()))
    add("H1", "sensitivity", f"dots, {layer}: H1 without cue covariates",
        one_sample(at(raw[raw["model"] == pm], "dots")["adv_groups"]))

    H = pd.DataFrame(rows)
    conf = H["role"] == "confirmatory"
    H.loc[conf, "p_holm"] = holm(H.loc[conf, "p"])
    bad_order = np.isfinite(g3["p_opposite"]) and g3["p_opposite"] < 0.05

    def verdict(r):
        if r["role"] != "confirmatory":
            return ""
        if not np.isfinite(r["p"]):
            return "not testable (needs 3+ seeds)"
        if r["hypothesis"] == "H1b" and bad_order:
            return "not supported: grid less precise than grouped"
        if r["p_holm"] < 0.05:
            return "supported"
        return "opposite direction" if r["p_opposite"] < 0.05 else "not supported"

    H["verdict"] = H.apply(verdict, axis=1)
    H.to_csv(base / "hypotheses.csv", index=False)
    adv.to_csv(base / "advantage.csv", index=False)
    ws = w.groupby(["model", "item", "layer_idx", "layer", "depth", "is_primary", "arrangement"]).agg(
        w_mean=("weber_w", "mean"), w_sd=("weber_w", "std"), w_raw_mean=("weber_w_raw", "mean"),
        choice_acc=("choice_acc", "mean"), decode_r=("decode_r", "mean"), b_size=("b_size", "mean"),
        b_spacing=("b_spacing", "mean"), seeds_at_bound=("at_bound", "sum"), seeds=("seed", "nunique")).reset_index()
    ws.to_csv(base / "weber_summary.csv", index=False)
    pw = _annotate(_read(ph_dirs, "core_weber"), cfg)
    two = [pm, pb]
    sel = lambda d: d[d["model"].isin(two)] if not d.empty else d
    figures(base, sel(w), sel(adv), sel(gc), sel(pw), info[pm]["label"])
    M = compare_models(cfg, info, adv, gc, ph, pm)
    if M is not None:
        M.to_csv(base / "models.csv", index=False)
        model_figures(base, cfg, info, adv, M, pm)
    _summary(base, cfg, H, ws[ws["model"].isin(two)], sel(pw), ph[ph["model"].isin(two)] if not ph.empty else ph,
             main, n_seeds, want, layer, M)
    print(H[["hypothesis", "role", "test", "n", "estimate", "p", "p_holm", "verdict"]].to_string(index=False))
    print(f"[aggregate] {rel(base / 'summary.md')}")
    return H


# ---------------------------------------------------------------- figures
COL = {"random": "#257de0", "groups": "#f47230", "grid": "#00b894", "scattered": "#257de0", "grouped": "#f47230"}
MARK = {"random": "o", "groups": "s", "grid": "^", "scattered": "o", "grouped": "s"}
INK, MUTED = "#222222", "#6b6b6b"


def _ci(d, by, col):
    g = d.groupby(by)[col]
    return g.mean(), (g.sem() * stats.t.ppf(0.975, np.maximum(g.count() - 1, 1))).fillna(0)


def _style(ax, layers, title):
    ax.set_xticks(range(len(layers)), layers, fontsize=8, color=MUTED)
    ax.tick_params(axis="y", labelsize=8, colors=MUTED)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.set_title(title, fontsize=10, color=INK, loc="left")


def figures(base, w, adv, gc, pw, label="ResNet-50") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fd = base / "figures"
    fd.mkdir(exist_ok=True)
    layers = w.drop_duplicates("layer_idx").sort_values("layer_idx")["layer"].tolist()
    names = {False: f"pretrained {label}", True: f"untrained {label}"}

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fd / name, dpi=200)
        plt.close(fig)

    def lines(ax, d, col, label, color, marker, dash="-", log=False):
        """Mean and 95% CI across seeds; for log=True both are computed on log values."""
        m, e = _ci(d.assign(v=np.log(d[col]) if log else d[col]), "layer_idx", "v")
        yerr = np.vstack([np.exp(m) - np.exp(m - e), np.exp(m + e) - np.exp(m)]) if log else e
        m = np.exp(m) if log else m
        ax.errorbar(m.index, m, yerr=yerr, color=color, marker=marker, ms=6, lw=2, ls=dash, elinewidth=1.2, capsize=0, label=label)

    items = [i for i in ("dots", "clipart") if (w["item"] == i).any()]
    # 1. Weber fraction by layer (H1, H1b)
    fig, axes = plt.subplots(len(items), 2, figsize=(9, 3.1 * len(items)), squeeze=False, sharey=True)
    for i, it in enumerate(items):
        for j, u in enumerate((False, True)):
            ax, d = axes[i][j], w[(w["item"] == it) & (w["untrained"] == u)]
            for a in ("random", "groups", "grid"):
                lines(ax, d[d["arrangement"] == a], "weber_w", a, COL[a], MARK[a], log=True)
            ax.set_yscale("log")
            _style(ax, layers, f"{names[u]}, {it}")
        axes[i][0].set_ylabel("Weber fraction w (lower = more precise)", fontsize=8, color=INK)
    axes[0][0].legend(fontsize=8, frameon=False)
    save(fig, "weber_by_layer.png")
    # 2. grouping advantage by layer (H2b)
    fig, axes = plt.subplots(1, len(items), figsize=(4.5 * len(items), 3.2), squeeze=False, sharey=True)
    for ax, it in zip(axes[0], items):
        for u, c, mk in ((False, "#6a4ce2", "o"), (True, "#8a8a8a", "s")):
            lines(ax, adv[(adv["item"] == it) & (adv["untrained"] == u)], "adv_groups", names[u], c, mk, "--" if u else "-")
        ax.axhline(0, color=MUTED, lw=1)
        _style(ax, layers, it)
    axes[0][0].set_ylabel("log(w random / w groups), > 0 = grouping helps", fontsize=8, color=INK)
    axes[0][0].legend(fontsize=8, frameon=False)
    save(fig, "grouping_advantage_by_layer.png")
    # 3. group count vs total (H2a)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), squeeze=False, sharey=True)
    for ax, u in zip(axes[0], (False, True)):
        d = gc[(gc["item"] == "dots") & (gc["untrained"] == u)]
        lines(ax, d, "r_group_count", "group count (total held constant)", "#ee7fac", "D")
        lines(ax, d, "r_total", "total (group count held constant)", "#008a17", "o")
        ax.axhline(0, color=MUTED, lw=1)
        _style(ax, layers, f"{names[u]}, dots")
    axes[0][0].set_ylabel("decoding (partial r)", fontsize=8, color=INK)
    axes[0][0].legend(fontsize=8, frameon=False)
    save(fig, "group_count_vs_total.png")
    # 4. photos (H3)
    if not pw.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), squeeze=False, sharey=True)
        for ax, u in zip(axes[0], (False, True)):
            for a in ("scattered", "grouped"):
                d = pw[(pw["arrangement"] == a) & (pw["untrained"] == u)].sort_values("layer_idx")
                ax.plot(d["layer_idx"], d["weber_w"], color=COL[a], marker=MARK[a], ms=6, lw=2, label=a)
            ax.set_yscale("log")
            _style(ax, pw.drop_duplicates("layer_idx").sort_values("layer_idx")["layer"].tolist(), f"{names[u]}, photos")
        axes[0][0].set_ylabel("Weber fraction w (lower = more precise)", fontsize=8, color=INK)
        axes[0][0].legend(fontsize=8, frameon=False)
        save(fig, "photos_weber_by_layer.png")


def _summary(base, cfg, H, ws, pw, ph, main, n_seeds, want, layer, M=None) -> None:
    from .report import _md

    hr = cfg["analysis"].get("human_reference") or {}
    md = [f"# Core results: `{cfg['base_run_name']}`\n",
          f"{n_seeds} of {want} replicates. Advantage = log(w_random / w_structured); > 0 means structure helps. "
          f"Tests use `{layer}`; p-values are one-sided, Holm-corrected over the confirmatory tests.\n",
          "## Hypotheses\n", _md(H, ["hypothesis", "role", "test", "n", "estimate", "lo", "hi", "p", "p_holm", "verdict"], "{:.4f}"),
          f"## Weber fractions at `{layer}`\n",
          _md(ws[ws["layer"] == layer], ["model", "item", "arrangement", "w_mean", "w_sd", "w_raw_mean", "choice_acc",
                                        "decode_r", "b_size", "b_spacing", "seeds_at_bound"], "{:.3f}")]
    if ws["seeds_at_bound"].sum():
        md.append("`seeds_at_bound` > 0: w hit the search limit (0.01 or 5) in that many seeds. Near 5 the decoder is at "
                  "chance, so an advantage computed from it means little.\n")
    if hr:
        human = float(np.log(hr["w_random"] / hr["w_groups"]))
        md += ["## Compared with people\n",
               f"Human log advantage {human:.3f} (w {hr['w_random']} random, {hr['w_groups']} grouped; {hr['source']}). "
               f"Model, dots, `{layer}`: {main['adv_groups'].mean():.3f}. Compare direction and relative size only: counts, "
               "task and display differ, and the human stimuli were not these images.\n"]
    if not pw.empty:
        md += ["## Real photos (PixMo-Count)\n", _md(pw, ["model", "layer", "arrangement", "weber_w", "weber_w_raw", "choice_acc",
                                                        "decode_r", "n_images", "at_bound"], "{:.3f}"),
               _md(ph, ["model", "layer", "advantage", "null_lo", "null_hi", "p_greater", "permutations", "n_per_layout"], "{:.4f}")]
    if M is not None:
        md += _models_md(M, cfg)
    md += ["## Figures\n"] + [f"![{p.stem}](figures/{p.name})\n" for p in sorted((base / "figures").glob("*.png"))]
    (base / "summary.md").write_text("\n".join(md), encoding="utf-8")


# ---------------------------------------------------------------- model comparison (exploratory)
TESTS = {  # column prefix -> what it tests (all one-sided, > 0)
    "dots": "grouping advantage, dots, last layer",
    "clipart": "grouping advantage, clip art, last layer",
    "vs_untrained": "advantage minus its untrained baseline, dots",
    "slope": "rise of the advantage from first to last layer, dots",
    "h2a": "decoding depth, group count minus total (fraction of network)",
    "h2a_nofirst": "the same without the first layer",
}


def compare_models(cfg, info, adv, gc, ph, pm) -> pd.DataFrame | None:
    """One row per model. Every test is Holm-corrected across the pretrained models (untrained rows are
    reference values, left out of the correction). None when the run has only one pretrained model."""
    keys = [k for k in info if k in set(adv["model"])]
    if sum(not info[k]["untrained"] for k in keys) < 2:
        return None
    rows = []
    for k in keys:
        a = adv[adv["model"] == k]
        dots = a[(a["item"] == "dots") & a["is_primary"]].set_index("seed")
        r = dict(model=k, label=info[k]["label"], group=info[k]["group"], untrained=info[k]["untrained"],
                 primary=k == pm, layer=dots["layer"].iloc[0] if len(dots) else "", seeds=dots.index.nunique())
        res = {"dots": one_sample(dots["adv_groups"]),
               "slope": one_sample(_slope(a[a["item"] == "dots"], "adv_groups", "depth"))}
        clip = a[(a["item"] == "clipart") & a["is_primary"]]
        if len(clip):
            res["clipart"] = one_sample(clip["adv_groups"])
        b = info[k]["baseline"]
        if b and (adv["model"] == b).any():
            bd = adv[(adv["model"] == b) & (adv["item"] == "dots") & adv["is_primary"]].set_index("seed")
            res["vs_untrained"] = one_sample((dots["adv_groups"] - bd["adv_groups"]).dropna())
        g = gc[(gc["model"] == k) & (gc["item"] == "dots")]
        if len(g):
            res["h2a"] = one_sample(_depth_diff(g, "depth"))
            res["h2a_nofirst"] = one_sample(_depth_diff(g[g["layer_idx"] > 0], "depth"))
        for t, v in res.items():
            r.update({f"{t}_{c}": v[c] for c in ("estimate", "lo", "hi", "p")})
        p = ph[ph["model"] == k] if not ph.empty else ph
        if len(p):
            r.update(photo_estimate=p["advantage"].iloc[0], photo_p=p["p_greater"].iloc[0])
        rows.append(r)
    M = pd.DataFrame(rows)
    tr = ~M["untrained"]
    for t in [*TESTS, "photo"]:
        if f"{t}_p" in M:
            M.loc[tr, f"{t}_p_holm"] = holm(M.loc[tr, f"{t}_p"])
    return M


def _models_md(M, cfg) -> list[str]:
    hr = cfg["analysis"].get("human_reference") or {}
    human = f" People: {np.log(hr['w_random'] / hr['w_groups']):.3f}." if hr else ""

    def cell(r, t, d=3):
        e = r.get(f"{t}_estimate")
        if e is None or not np.isfinite(e):
            return "n/a"
        star = "*" if np.isfinite(r.get(f"{t}_p_holm", np.nan)) and r[f"{t}_p_holm"] < 0.05 else ""
        return f"{e:.{d}f}{star}"

    head = ["model", "group", "last layer", "dots", "95% CI", "clip art", "vs untrained", "rise over layers",
            "H2a depth", "H2a w/o first", "photos (p)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in M.iterrows():
        ci = f"[{r['dots_lo']:.3f}, {r['dots_hi']:.3f}]" if np.isfinite(r.get("dots_lo", np.nan)) else "n/a"
        ph = f"{r['photo_estimate']:.3f} ({r['photo_p']:.3f})" if np.isfinite(r.get("photo_estimate", np.nan)) else "not evaluated"
        name = f"**{r['label']}**" if r["primary"] else r["label"]
        grp = "" if pd.isna(r.get("group")) else str(r["group"])
        lay = "" if pd.isna(r.get("layer")) else str(r["layer"])
        lines.append("| " + " | ".join([name, grp, lay, cell(r, "dots"), ci, cell(r, "clipart"),
                                          cell(r, "vs_untrained"), cell(r, "slope"), cell(r, "h2a"),
                                          cell(r, "h2a_nofirst"), ph]) + " |")
    return ["## Model comparison (exploratory)\n",
            "Grouping advantage log(w_random / w_groups) at each model's last readout layer, mean over seeds; > 0 means "
            f"grouping helps.{human} `*` = p < 0.05 one-sided after Holm correction across the trained models evaluated on each test, "
            "separately for each column (untrained rows are references, not tested; `n/a` / `not evaluated` = not tested on that stimulus set). "
            "Depth columns are in fractions of the network (0 = first readout layer, 1 = last), so models with different numbers of layers line up. "
            "Photos: permutation p. The confirmatory tests above use the bold model only; full numbers in `models.csv`.\n",
            "\n".join(lines) + "\n"]


def model_figures(base, cfg, info, adv, M, pm) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fd = base / "figures"
    fd.mkdir(exist_ok=True)
    hr = cfg["analysis"].get("human_reference") or {}
    human = float(np.log(hr["w_random"] / hr["w_groups"])) if hr else None
    series = ["#257de0", "#f47230", "#00b894", "#9b59b6", "#e11d48", "#0284c7", "#ca8a04", "#475569"]
    marks = ["o", "s", "^", "D", "v", "P", "X", "*"]
    dashes = ["-", "-", "-", "-", "--", "-.", ":", "-"]
    PRE, UNT = "#6a4ce2", "#9a9a9a"

    # 1. dot plot: advantage at the last layer, trained vs its untrained baseline
    T = M[~M["untrained"]].reset_index(drop=True)
    items = [i for i in ("dots", "clipart") if f"{i}_estimate" in T]
    fig, axes = plt.subplots(1, len(items), figsize=(4.8 * len(items), 0.42 * len(T) + 1.5), squeeze=False, sharey=True)
    y = np.arange(len(T))[::-1]
    for ax, it in zip(axes[0], items):
        labeled_unt, labeled_tr = False, False
        for yi, (_, r) in zip(y, T.iterrows()):
            b = info[r["model"]]["baseline"]
            ub = adv[(adv["model"] == b) & (adv["item"] == it) & adv["is_primary"]]["adv_groups"] if b else pd.Series(dtype=float)
            if len(ub):
                m, e = ub.mean(), stats.sem(ub) * stats.t.ppf(0.975, max(len(ub) - 1, 1))
                ax.errorbar(m, yi - 0.18, xerr=e, fmt="s", ms=5, mfc="white", mec=UNT, color=UNT, elinewidth=1.2,
                            label="untrained, same architecture" if not labeled_unt else None)
                labeled_unt = True
            est = r.get(f"{it}_estimate", np.nan)
            if np.isfinite(est):
                ax.errorbar(est, yi + 0.08, xerr=[[est - r[f"{it}_lo"]], [r[f"{it}_hi"] - est]],
                            fmt="o", ms=6, color=PRE, elinewidth=1.4,
                            label="trained" if not labeled_tr else None)
                labeled_tr = True
            else:
                ax.text(0.02, yi + 0.08, "not evaluated", fontsize=6.5, color=MUTED, va="center", ha="left")
        ax.axvline(0, color=MUTED, lw=1)
        if human is not None:
            ax.axvline(human, color=INK, lw=1, ls=":")
            ax.text(human, y[0] + 0.7, " people", fontsize=7, color=INK, va="bottom")
        ax.set_yticks(y, [("► " if p else "") + l for l, p in zip(T["label"], T["primary"])], fontsize=8, color=INK)
        ax.tick_params(axis="x", labelsize=8, colors=MUTED)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.set_title(f"{it}, last layer", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("log(w random / w groups), > 0 = grouping helps", fontsize=8, color=INK)
        ax.set_ylim(-0.7, len(T) - 0.1)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(fd / "model_comparison.png", dpi=200)
    plt.close(fig)

    # 2. advantage over relative depth, one panel per model group; the primary model is the dashed reference
    groups = [g for g in dict.fromkeys(T["group"]) if g]
    if not groups:
        return
    d = adv[adv["item"] == "dots"]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.0 * len(groups), 3.6), squeeze=False, sharey=True)
    for ax, g in zip(axes[0], groups):
        ref = d[d["model"] == pm].groupby("depth")["adv_groups"].mean()
        ax.plot(ref.index, ref.values, color=INK, lw=1.4, ls="--", label=info[pm]["label"])
        members = [k for k in T["model"] if info[k]["group"] == g and k != pm]
        for idx_m, k in enumerate(members):
            c = series[idx_m % len(series)]
            mk = marks[idx_m % len(marks)]
            ls = dashes[idx_m % len(dashes)]
            dm = d[d["model"] == k]
            m, e = _ci(dm, "depth", "adv_groups")
            ax.errorbar(m.index, m, yerr=e, color=c, marker=mk, ms=4.5, lw=1.8, ls=ls, elinewidth=1, capsize=0, label=info[k]["label"])
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks([0, 0.5, 1], ["first", "middle", "last"], fontsize=8, color=MUTED)
        ax.tick_params(axis="y", labelsize=8, colors=MUTED)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.set_title(g, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("readout layer (relative depth)", fontsize=8, color=INK)
        ax.legend(fontsize=6.5, frameon=False, loc="best")
    axes[0][0].set_ylabel("dots: log(w random / w groups)", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(fd / "advantage_by_depth_models.png", dpi=200)
    plt.close(fig)


def ensure_models_archive_unpacked(runs=("models", "models_photos")) -> None:
    import tarfile

    archive = ROOT / "results_light.tgz"
    missing = [r for r in runs if not (ROOT / "results" / r).exists()]
    if not missing or not archive.exists():
        return
    prefixes = tuple(f"results/{r}/" for r in missing)
    with tarfile.open(archive, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.name.startswith(prefixes) and ".." not in m.name and not m.name.startswith("/")]
        tf.extractall(ROOT, members=members)


def publish_model_comparison(src_dir, docs_dir=None, min_seeds: int = 3, force: bool = False):
    import shutil
    from pathlib import Path

    src = Path(src_dir)
    docs = Path(docs_dir) if docs_dir is not None else ROOT / "docs"
    models_csv = src / "models.csv"
    if not models_csv.exists():
        raise FileNotFoundError(f"Missing {models_csv}; run combine-models first")
    M = pd.read_csv(models_csv)
    if not force and (M["seeds"].min() < min_seeds or len(M) < 2):
        raise ValueError(f"Refusing to publish partial results (min seeds={M['seeds'].min()} < {min_seeds}); pass force=True to override")

    comp_dir = docs / "model_comparison_results"
    fig_dst = docs / "figures"
    comp_dir.mkdir(parents=True, exist_ok=True)
    fig_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("model_comparison.png", "advantage_by_depth_models.png"):
        p = src / "figures" / fname
        if p.exists():
            shutil.copy2(p, fig_dst / fname)
    for fname in ("models.csv", "hypotheses.csv", "weber_summary.csv", "advantage.csv"):
        p = src / fname
        if p.exists():
            shutil.copy2(p, comp_dir / fname)
    sum_p = src / "summary.md"
    if sum_p.exists():
        import re

        lines_out = []
        for line in sum_p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^!\[([^\]]*)\]\(figures/([^)]+)\)$", line.strip())
            if m:
                if (fig_dst / m.group(2)).exists():
                    lines_out.append(f"![{m.group(1)}](../figures/{m.group(2)})")
            else:
                lines_out.append(line)
        (comp_dir / "summary.md").write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return comp_dir
