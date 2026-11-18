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
from .arrange import grid_shape, valid_group_sizes
from .scenes import render_scene
from .sets import render_set
from .symbols import render_symbol


def build_synthetic(cfg: dict, force: bool = False) -> pd.DataFrame:
    out = stimuli_dir(cfg)
    man_path = out / "manifest.csv"
    sig = json.dumps({k: cfg[k] for k in ("seed", "image_size", "numbers", "stimuli")}, sort_keys=True)
    if man_path.exists() and (out / "params.json").exists() and not force:
        if (out / "params.json").read_text() == sig:
            print(f"[stimuli] reusing {rel(man_path)}")
            return pd.read_csv(man_path)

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
    group_sizes = sc.get("group_sizes", [2, 3, 4, 5, 6])
    for item in sc.get("items", []):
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
    for item in fac.get("items", []):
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
    df["unit"] = df["format"] + "/" + df["condition"]
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(man_path, index=False)
    (out / "params.json").write_text(sig)
    print(f"[stimuli] wrote {len(df)} images -> {rel(man_path)}")
    return df
