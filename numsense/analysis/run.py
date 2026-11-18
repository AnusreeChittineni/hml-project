"""Run all analyses over every (model, layer, unit) and write CSV tables, figures and a report."""
from __future__ import annotations

import itertools
import json
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import rel, run_dir
from ..models.registry import model_key
from .confounds import partial_rsa
from .core import cosine, means_by_number, number_line, similarity_effects
from .crossformat import cross_unit, crossmodal
from .grouping import matched_counts, transfer_bias, unit_tuning, weber_by_arrangement
from .probes import probe_unit
from .scenes import scene_analysis, zeroshot_scenes

# scene conditions without a single well-defined number are excluded from per-unit analyses
EXCLUDE_UNITS = {"scene/incongruent", "scene/multi_category"}


def _units(man: pd.DataFrame) -> list[str]:
    ok = man["variant"].isna() | (man["variant"] == "full")
    return sorted(u for u in man.loc[ok, "unit"].unique() if u not in EXCLUDE_UNITS)


def _unit_mask(man, unit):
    return ((man["unit"] == unit) & (man["variant"].isna() | (man["variant"] == "full"))).to_numpy()


def _key_pair(ua: str, ub: str) -> bool:
    fa, ca = ua.split("/", 1)
    fb, cb = ub.split("/", 1)
    if fa != fb:
        return True
    synth = lambda c: not (c.startswith("natural") or c.startswith("handwritten") or c.startswith("own"))
    return synth(ca) != synth(cb)  # same format, synthetic vs natural: appearance generalisation


STRUCT_ARRS = ["random", "groups", "grid"]


def _grouping_inputs(man: pd.DataFrame, min_per: int):
    """Per item type: rows of random/groups/grid arrays + the counts all three share; factorial rows."""
    grouping, factorial = {}, {}
    if "arrangement" not in man or "item" not in man:
        return grouping, factorial
    syn = man[(man["source"] == "synthetic") & (man["format"] == "set")]
    for item, d in syn.groupby("item"):
        s = d[d["arrangement"].isin(STRUCT_ARRS)]
        arrs = [a for a in STRUCT_ARRS if (s["arrangement"] == a).any()]
        if len(arrs) >= 2:
            counts = matched_counts(s, arrs, min_per)
            if len(counts) >= 4:
                grouping[item] = dict(idx=s.index.to_numpy(), df=s.reset_index(drop=True), counts=counts)
        f = d[d["arrangement"] == "factorial"]
        if len(f):
            factorial[item] = (f.index.to_numpy(), f.reset_index(drop=True))
    return grouping, factorial


def analyze(cfg: dict, man: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from scipy.optimize import OptimizeWarning

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=OptimizeWarning)  # ratio-effect curve_fit on flat data
    acfg = cfg["analysis"]
    rd = run_dir(cfg)
    fdir = rd / "features"
    min_per, min_k = acfg["min_per_number"], acfg["min_numbers"]
    units = _units(man)
    nums = man["number"].to_numpy()
    tables = {k: [] for k in ["effects", "crossformat", "crossmodal", "confounds", "probes", "zeroshot", "scenes",
                              "zeroshot_scenes", "grouping_weber", "grouping_transfer", "grouping_units", "zeroshot_arrangement"]}
    simmats = {}
    grouping_sets, factorial_sets = _grouping_inputs(man, min_per)

    for m in cfg["models"]:
        key = model_key(m)
        meta = json.loads((fdir / f"{key}.json").read_text())
        F = np.load(fdir / f"{key}.npz")
        layers = meta["layers"]
        tag = dict(model=key, arch=m["name"], family=meta["family"], untrained=meta["untrained"])
        for li, ln in enumerate(tqdm(layers, desc=f"analyze {key}")):
            X = F[f"L::{ln}"].astype(np.float32)
            if float(X.std(0).max()) < 1e-8:
                # e.g. torchvision zero-initialises ViT heads: untrained `heads` output is constant
                print(f"[analyze] {key}/{ln}: constant activations, skipped")
                continue
            lt = dict(tag, layer=ln, layer_idx=li, depth=li / max(1, len(layers) - 1))
            # 1-2. similarity effects + number line, per unit; full range and the classic 1-9 range
            for u in units:
                mk = _unit_mask(man, u)
                ns_all, M_all = means_by_number(X[mk], nums[mk], min_per)
                for rng_name, sel in (("all", ns_all > 0), ("1-9", ns_all <= 9)):
                    if rng_name == "1-9" and sel.all():
                        continue  # identical to "all"
                    ns, M = ns_all[sel], M_all[sel]
                    if len(ns) < min_k:
                        continue
                    S = cosine(M)
                    tables["effects"].append(dict(lt, unit=u, range=rng_name, **similarity_effects(S, ns), **number_line(S, ns)))
                    if li == len(layers) - 1 and rng_name == "all":
                        simmats[(key, u)] = (ns, S)
            # 2b. structure: precision (Weber w), bias, and total-vs-group-size units
            for item, g in grouping_sets.items():
                Xi = X[g["idx"]]
                for r in weber_by_arrangement(Xi, g["df"], g["counts"], acfg.get("weber_max_ratio", 1.5),
                                              acfg.get("weber_max_pairs", 40), acfg.get("weber_folds", 3), cfg["seed"]):
                    tables["grouping_weber"].append(dict(lt, item=item, **r))
                for r in transfer_bias(Xi, g["df"], g["counts"], "random", acfg["probe_pca"], acfg["probe_folds"], cfg["seed"]):
                    tables["grouping_transfer"].append(dict(lt, item=item, **r))
            for item, (idx, fdf) in factorial_sets.items():
                r = unit_tuning(X[idx], fdf, seed=cfg["seed"])
                if r:
                    tables["grouping_units"].append(dict(lt, item=item, **r))
            # 3. cross-format
            pairs = [(a, b) for a, b in itertools.combinations(units, 2)
                     if acfg.get("cross_pairs", "key") == "all" or _key_pair(a, b)]
            for a, b in pairs:
                ma, mb = _unit_mask(man, a), _unit_mask(man, b)
                r = cross_unit(X[ma], nums[ma], X[mb], nums[mb], min_per, min_k)
                if r:
                    tables["crossformat"].append(dict(lt, unit_a=a, unit_b=b, **r))
            # 5. confounds (set units with cue columns)
            for u in units:
                if not u.startswith("set/"):
                    continue
                mk = _unit_mask(man, u)
                r = partial_rsa(X[mk], man[mk], acfg["max_images_rsa"], cfg["seed"])
                if r:
                    tables["confounds"].append(dict(lt, unit=u, **r))
            # 6. probes
            for u in units:
                mk = _unit_mask(man, u)
                r = probe_unit(X[mk], nums[mk], acfg["probe_folds"], acfg["probe_pca"], cfg["seed"])
                if r:
                    tables["probes"].append(dict(lt, unit=u, **r))
            # 7. scenes
            for r in scene_analysis(X, man, {"set": acfg["probe_train_unit"], "digit": acfg["digit_probe_train_unit"]},
                                    acfg["probe_pca"]):
                tables["scenes"].append(dict(lt, **r))

        # 4. CLIP: cross-modal + text-only number line + zero-shot behaviour
        if "zs_pred" in F.files:
            tn = F["text_numbers"]
            Xe = F["L::embed"].astype(np.float32)
            for kind in ("digit", "word", "objects"):
                T = F[f"text::{kind}"]
                S = cosine(T)
                tables["effects"].append(dict(tag, layer="text_encoder", layer_idx=-1, depth=np.nan, range="all",
                                              unit=f"text/{kind}", **similarity_effects(S, tn), **number_line(S, tn)))
                for u in units:
                    mk = _unit_mask(man, u)
                    r = crossmodal(Xe[mk], nums[mk], T, tn, min_per, min_k)
                    if r:
                        tables["crossmodal"].append(dict(tag, unit=u, text=kind, **r))
            zs = F["zs_pred"]
            for u in units:
                mk = _unit_mask(man, u) & (zs >= 0)
                if mk.sum() < 5:
                    continue
                p, n = zs[mk], nums[mk]
                tables["zeroshot"].append(dict(tag, unit=u, n=int(mk.sum()), exact_acc=float((p == n).mean()),
                                               mae=float(np.abs(p - n).mean()), tol2_acc=float((np.abs(p - n) <= 2).mean())))
            for r in zeroshot_scenes(zs, man):
                tables["zeroshot_scenes"].append(dict(tag, **r))
            # CLIP behaviour by arrangement at matched counts (does structure help prompt-based counting?)
            for item, g in grouping_sets.items():
                d = g["df"]
                p_all = zs[g["idx"]]
                for a in STRUCT_ARRS:
                    m = ((d["arrangement"] == a) & d["number"].isin(g["counts"])).to_numpy() & (p_all >= 0)
                    if m.sum() < 5:
                        continue
                    p, n = p_all[m], d["number"].to_numpy()[m]
                    tables["zeroshot_arrangement"].append(dict(
                        tag, item=item, arrangement=a, n=int(m.sum()), exact_acc=float((p == n).mean()),
                        mae=float(np.abs(p - n).mean()), log_bias=float(np.mean(np.log(np.maximum(p, 1)) - np.log(n)))))

    dfs = {k: pd.DataFrame(v) for k, v in tables.items()}
    dfs["behavior_link"] = behavior_link(dfs["effects"], dfs["probes"])
    from ..models.vlm import summarize_vlm

    dfs["vlm"] = summarize_vlm(cfg)
    for k, df in dfs.items():
        if not df.empty:
            df.to_csv(rd / f"{k}.csv", index=False)
    from .report import write_report

    write_report(cfg, man, dfs, simmats)
    print(f"[analyze] tables + report in {rel(rd)}")
    return dfs


def behavior_link(effects: pd.DataFrame, probes: pd.DataFrame) -> pd.DataFrame:
    """H5: does internal human-likeness (distance/ratio effects) track readout accuracy?"""
    if effects.empty or probes.empty:
        return pd.DataFrame()
    if "range" in effects:
        effects = effects[effects["range"] == "all"]
    j = effects.merge(probes, on=["model", "arch", "family", "untrained", "layer", "layer_idx", "unit"], suffixes=("", "_p"))
    rows = []
    for (scope, g) in [("all", j)] + [(f"family={f}", g) for f, g in j.groupby("family")] + [(f"model={m}", g) for m, g in j.groupby("model")]:
        if len(g) < 5:
            continue
        r = dict(scope=scope, n=len(g))
        for eff in ["distance_rho", "ratio_rho", "mnl_rho"]:
            for beh in ["probe_r2", "exact_acc", "weber_w"]:
                if eff in g and beh in g:
                    r[f"{eff}~{beh}"] = g[[eff, beh]].corr(method="spearman").iloc[0, 1]
        rows.append(r)
    return pd.DataFrame(rows)
