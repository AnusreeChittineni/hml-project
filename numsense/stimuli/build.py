"""Build the synthetic stimulus set and its manifest.

Manifest columns (shared with the dataset loaders):
  image_path, source, format, condition, unit, number, category, variant, scene_id,
  set_number, symbol_number, distractor_number, + cue columns
"""
from __future__ import annotations

import json
import random

import pandas as pd
from tqdm import tqdm

from ..config import rel, stimuli_dir
from .cues import size_spacing
from .arrange import grid_shape, valid_group_sizes
from .matched import draw_yokes, place_matched
from .scenes import render_scene
from .sets import render_set
from .symbols import render_symbol


def _matched_rows(cfg: dict, save) -> list[dict]:
    """Core design: every arrangement of a count is drawn from the same yokes (item size, convex hull,
    icon type, background). If a yoke cannot be laid out in some arrangement it is replaced for ALL of
    them, so the arrangements stay matched."""
    sc, size, seed = cfg["stimuli"], cfg["image_size"], cfg["seed"]
    K, jit = sc["per_cell"], sc["jitter"]
    asp = jit.get("grid_max_aspect", 2.0)
    fac = sc.get("factorial") or {}
    rows, replaced = [], 0
    for n in tqdm(cfg["numbers"], desc="matched stimuli"):
        cells = []
        for arr in sc["arrangements"]:
            if arr == "groups":
                cells += [("groups", g) for g in valid_group_sizes(n, sc["group_sizes"])]
            elif arr == "random" or grid_shape(n, asp):
                cells.append((arr, None))
        if n in fac.get("totals", []):
            cells += [("factorial", g) for g in fac["group_sizes"]]
        yokes = draw_yokes(n, K, seed, jit)
        for item in sc["items"]:
            for i in range(K):
                for attempt in range(40):
                    y = yokes[i] if attempt == 0 else draw_yokes(n, K, f"{seed}/{item}/{i}/{attempt}", jit)[0]
                    rngs = {c: random.Random(f"{seed}/{item}/{n}/{i}/{attempt}/{c}") for c in cells}
                    try:
                        lay = {c: place_matched(n, y["radius"], y["hull"], "groups" if c[0] == "factorial" else c[0],
                                                rngs[c], size, c[1], max_aspect=asp) for c in cells}
                        break
                    except ValueError:
                        replaced += 1
                else:
                    raise RuntimeError(f"no matched layout for {item} n={n}: widen stimuli.jitter")
                for (arr, g), (placed, meta) in lay.items():
                    img, m = render_set(item, n, rngs[(arr, g)], size, category=y["category"], bg=y["bg"],
                                        layout=(placed, meta))
                    m["arrangement"] = arr
                    cond = f"{item}_{arr}"
                    name = f"n{n:02d}" + (f"_g{g}" if g else "") + f"_{i:04d}.png"
                    rows.append(dict(image_path=save(img, f"set/{cond}", name), source="synthetic", format="set",
                                     condition=cond, number=n, item=item, yoke=i, **m, **size_spacing(m, n)))
    print(f"[stimuli] matched design: {len(rows)} images, {replaced} yokes redrawn")
    return rows


def _check_source_stimuli(cfg: dict, sig: str) -> pd.DataFrame | None:
    from ..config import ROOT, resolve

    src_base = cfg.get("stimuli_source_run")
    if not src_base:
        return None
    src_name = f"{src_base}/seed{cfg['seed']}" if cfg.get("n_seeds") else src_base
    src_dir = ROOT / "data" / "stimuli" / src_name
    man_p, par_p = src_dir / "manifest.csv", src_dir / "params.json"
    if not (man_p.exists() and par_p.exists()):
        return None
    if par_p.read_text() != sig:
        return None
    df = pd.read_csv(man_p)
    if df.empty or not all(resolve(p).exists() for p in df["image_path"]):
        return None
    print(f"[stimuli] reusing verified source manifest {rel(man_p)} ({len(df)} images)")
    return df


def verify_eval_disjoint_from_train(man: pd.DataFrame, cfg: dict) -> None:
    from ..config import ROOT

    if man.empty:
        return
    eval_paths = set(man["image_path"].astype(str))
    for p in eval_paths:
        if "/developmental/" in p or "\\developmental\\" in p:
            raise AssertionError(f"Evaluation manifest references developmental stimulus path: {p}")
    train_run = cfg.get("train_stimuli_check_run", "developmental")
    tr_man = ROOT / "data" / "stimuli" / train_run / f"seed{cfg['seed']}" / "manifest.csv"
    if tr_man.exists():
        tdf = pd.read_csv(tr_man)
        tr_paths = set(tdf.loc[tdf["split"].isin(["train_mixed", "train_random"]), "image_path"].astype(str))
        overlap = eval_paths & tr_paths
        if overlap:
            raise AssertionError(f"Evaluation stimuli overlap with developmental training stimuli: {len(overlap)} shared paths")


def build_synthetic(cfg: dict, force: bool = False) -> pd.DataFrame:
    out = stimuli_dir(cfg)
    man_path = out / "manifest.csv"
    sig = json.dumps({k: cfg[k] for k in ("seed", "image_size", "numbers", "stimuli")}, sort_keys=True)
    if not force:
        reused = _check_source_stimuli(cfg, sig)
        if reused is not None:
            verify_eval_disjoint_from_train(reused, cfg)
            return reused
    if man_path.exists() and (out / "params.json").exists() and not force:
        if (out / "params.json").read_text() == sig:
            print(f"[stimuli] reusing {rel(man_path)}")
            df = pd.read_csv(man_path)
            verify_eval_disjoint_from_train(df, cfg)
            return df

    rng = random.Random(cfg["seed"])
    size, numbers, sc = cfg["image_size"], cfg["numbers"], cfg["stimuli"]
    K = sc.get("per_cell", sc.get("per_number", 12))
    rows = []

    def save(img, sub, name):
        p = out / sub / name
        p.parent.mkdir(parents=True, exist_ok=True)
        img.save(p)
        return rel(p)

    skipped = []

    def add_set(item, arrangement, n, g, i, unit_arr=None):
        for attempt in range(30):  # random spacing/rotation: some draws don't fit, so redraw
            try:
                img, meta = render_set(item, n, rng, size, arrangement=arrangement, group_size=g)
                break
            except ValueError as e:
                err = e
        else:
            skipped.append(f"{item}/{arrangement} n={n} g={g}: {err}")
            return False
        cond = f"{item}_{unit_arr or arrangement}"
        name = f"n{n:02d}" + (f"_g{g}" if g else "") + f"_{i:04d}.png"
        meta["arrangement"] = unit_arr or meta["arrangement"]
        rows.append(dict(image_path=save(img, f"set/{cond}", name), source="synthetic", format="set",
                         condition=cond, number=n, item=item, **meta))
        return True

    # structured sets: same counts as random scatter, groups of g, and r x c grids
    matched = bool(sc.get("jitter"))
    if matched:
        rows += _matched_rows(cfg, save)
    group_sizes = sc.get("group_sizes", [2, 3, 4, 5, 6])
    for item in [] if matched else sc.get("items", []):
        for arr in sc.get("arrangements", ["random"]):
            for n in tqdm(numbers, desc=f"set/{item}_{arr}"):
                gs = valid_group_sizes(n, group_sizes) if arr == "groups" else [None]
                if arr == "grid" and grid_shape(n) is None:
                    continue
                for g in gs:
                    for i in range(K):
                        if not add_set(item, arr, n, g, i):
                            break
    # factorial: totals x group sizes, fully crossed (unit-level total vs group-size analysis)
    fac = sc.get("factorial") or {}
    for item in [] if matched else fac.get("items", []):
        for n in fac.get("totals", []):
            for g in fac.get("group_sizes", []):
                for i in range(fac.get("per_cell", K)):
                    add_set(item, "groups", n, g, i, unit_arr="factorial")
    # classic Upadhyay & Varma ladder (random only)
    for cond in sc.get("sets", []):
        for n in tqdm(numbers, desc=f"set/{cond}"):
            for i in range(K):
                img, meta = render_set(cond, n, rng, size)
                rows.append(dict(image_path=save(img, f"set/{cond}", f"n{n:02d}_{i:04d}.png"),
                                 source="synthetic", format="set", condition=cond, number=n, item=cond, **meta))
    if skipped:
        uniq = sorted({s.split(":")[0] for s in skipped})
        print(f"[stimuli] skipped {len(uniq)} infeasible layouts, e.g. {uniq[:5]}")

    for fmt in sc.get("symbols", []):
        for n in tqdm(numbers, desc=f"{fmt}/rendered"):
            for i in range(K):
                img, meta = render_symbol(fmt, n, rng, size)
                rows.append(dict(image_path=save(img, f"{fmt}/rendered", f"n{n:02d}_{i:04d}.png"),
                                 source="synthetic", format=fmt, condition="rendered", number=n,
                                 category="symbol", **meta))

    scfg = sc.get("scenes") or {}
    sid = 0
    for kind in scfg.get("types", []):
        for n in tqdm(numbers, desc=f"scene/{kind}"):
            for i in range(scfg.get("per_cell", 8)):
                sym = n
                if kind == "incongruent":
                    sym = rng.choice([m for m in numbers if m != n])
                dn = rng.choice([m for m in numbers if m != n]) if kind == "multi_category" else 0
                variants = render_scene(kind, n, sym if kind != "set_only" and kind != "multi_category" else None,
                                        rng, size, distractor_n=dn)
                for var, (img, meta) in variants.items():
                    rows.append(dict(
                        image_path=save(img, f"scene/{kind}", f"n{n:02d}_{i:04d}_{var}.png"),
                        source="synthetic", format="scene", condition=kind, variant=var, scene_id=sid,
                        number=n, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in meta.items()}))
                sid += 1

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["unit"] = df["format"] + "/" + df["condition"]
    verify_eval_disjoint_from_train(df, cfg)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(man_path, index=False)
    (out / "params.json").write_text(sig)
    print(f"[stimuli] wrote {len(df)} images -> {rel(man_path)}")
    return df
