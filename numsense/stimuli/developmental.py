from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import rel, run_dir, stimuli_dir
from .arrange import grid_shape, valid_group_sizes
from .cues import size_spacing
from .matched import draw_yokes, place_matched
from .sets import render_set


def _save_img(out_dir, img, sub, name):
    p = out_dir / sub / name
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(p)
    return rel(p)


def _place_with_fallback(n, yoke_init, seed_prefix, arr, g, size, jit, asp, max_attempts=40):
    for attempt in range(max_attempts):
        y = yoke_init if attempt == 0 else draw_yokes(n, 1, f"{seed_prefix}/retry/{attempt}", jit)[0]
        rng = random.Random(f"{seed_prefix}/place/{attempt}/{arr}/{g}")
        try:
            placed, meta = place_matched(
                n,
                y["radius"],
                y["hull"],
                "groups" if arr == "factorial" else arr,
                rng,
                size,
                g,
                max_aspect=asp,
            )
            return y, rng, placed, meta
        except ValueError:
            continue
    raise RuntimeError(f"no layout for n={n} arr={arr} g={g}")


def _place_yoked_group(n, cells, yoke_init, seed_prefix, size, jit, asp, max_attempts=40):
    for attempt in range(max_attempts):
        y = yoke_init if attempt == 0 else draw_yokes(n, 1, f"{seed_prefix}/retry/{attempt}", jit)[0]
        rngs = {c: random.Random(f"{seed_prefix}/place/{attempt}/{c}") for c in cells}
        try:
            lay = {
                c: place_matched(
                    n,
                    y["radius"],
                    y["hull"],
                    "groups" if c[0] == "factorial" else c[0],
                    rngs[c],
                    size,
                    c[1],
                    max_aspect=asp,
                )
                for c in cells
            }
            return y, rngs, lay
        except ValueError:
            continue
    raise RuntimeError(f"no matched layout for n={n} cells={cells}")


def _build_train_split(split_name, numbers, per_count, group_sizes, random_only, seed, size, jit, asp, out_dir):
    rows = []
    seed_tag = f"dev/{seed}/{split_name}"
    for n in tqdm(numbers, desc=f"stimuli/{split_name}"):
        yokes = draw_yokes(n, per_count, seed_tag, jit)
        if random_only:
            schedule = [("random", None)] * per_count
        else:
            valid_g = valid_group_sizes(n, group_sizes)
            families = ["random"]
            if valid_g:
                families.append("groups")
            if n >= 4 and grid_shape(n, asp) is not None:
                families.append("grid")
            schedule = []
            for idx in range(per_count):
                fam = families[idx % len(families)]
                if fam == "groups":
                    g = valid_g[(idx // len(families)) % len(valid_g)]
                    schedule.append(("groups", g))
                else:
                    schedule.append((fam, None))
        for i, (arr, g) in enumerate(schedule):
            y, rng, placed, meta = _place_with_fallback(
                n, yokes[i], f"{seed_tag}/n{n}/i{i}", arr, g, size, jit, asp
            )
            img, m = render_set("dots", n, rng, size, category=y["category"], bg=y["bg"], layout=(placed, meta))
            m["arrangement"] = arr
            name = f"n{n:02d}_{arr}" + (f"_g{g}" if g else "") + f"_{i:04d}.png"
            rows.append(
                dict(
                    image_path=_save_img(out_dir, img, split_name, name),
                    source="synthetic",
                    format="set",
                    condition=f"dots_{arr}",
                    unit=f"set/dots_{arr}",
                    split=split_name,
                    seed_tag=seed_tag,
                    number=int(n),
                    item="dots",
                    yoke=int(i),
                    yoke_uid=f"{split_name}/{seed}/n{n}/y{i}",
                    **m,
                    **size_spacing(m, n),
                )
            )
    return rows


def _build_matched_split(split_name, numbers, per_cell, group_sizes, seed, size, jit, asp, out_dir):
    rows = []
    seed_tag = f"dev/{seed}/{split_name}"
    for n in tqdm(numbers, desc=f"stimuli/{split_name}"):
        cells = [("random", None)]
        for g in valid_group_sizes(n, group_sizes):
            cells.append(("groups", g))
        if n >= 4 and grid_shape(n, asp) is not None:
            cells.append(("grid", None))
        yokes = draw_yokes(n, per_cell, seed_tag, jit)
        for i in range(per_cell):
            y, rngs, lay = _place_yoked_group(n, cells, yokes[i], f"{seed_tag}/n{n}/i{i}", size, jit, asp)
            for (arr, g), (placed, meta) in lay.items():
                img, m = render_set(
                    "dots", n, rngs[(arr, g)], size, category=y["category"], bg=y["bg"], layout=(placed, meta)
                )
                m["arrangement"] = arr
                name = f"n{n:02d}" + (f"_g{g}" if g else "") + f"_{i:04d}.png"
                rows.append(
                    dict(
                        image_path=_save_img(out_dir, img, f"{split_name}/dots_{arr}", name),
                        source="synthetic",
                        format="set",
                        condition=f"dots_{arr}",
                        unit=f"set/dots_{arr}",
                        split=split_name,
                        seed_tag=seed_tag,
                        number=int(n),
                        item="dots",
                        yoke=int(i),
                        yoke_uid=f"{split_name}/{seed}/n{n}/y{i}",
                        **m,
                        **size_spacing(m, n),
                    )
                )
    return rows


def _build_factorial_split(split_name, totals, group_sizes, per_cell, seed, size, jit, asp, out_dir):
    rows = []
    seed_tag = f"dev/{seed}/{split_name}"
    for n in tqdm(totals, desc=f"stimuli/{split_name}"):
        for g in group_sizes:
            if n % g or n // g < 2:
                raise ValueError(f"Factorial cell n={n}, g={g} must have >= 2 equal groups")
        cells = [("factorial", int(g)) for g in group_sizes]
        yokes = draw_yokes(n, per_cell, seed_tag, jit)
        for i in range(per_cell):
            y, rngs, lay = _place_yoked_group(n, cells, yokes[i], f"{seed_tag}/n{n}/i{i}", size, jit, asp)
            for (arr, g), (placed, meta) in lay.items():
                img, m = render_set(
                    "dots", n, rngs[(arr, g)], size, category=y["category"], bg=y["bg"], layout=(placed, meta)
                )
                m["arrangement"] = "factorial"
                name = f"n{n:02d}_g{g}_{i:04d}.png"
                rows.append(
                    dict(
                        image_path=_save_img(out_dir, img, f"{split_name}/dots_factorial", name),
                        source="synthetic",
                        format="set",
                        condition="dots_factorial",
                        unit="set/dots_factorial",
                        split=split_name,
                        seed_tag=seed_tag,
                        number=int(n),
                        item="dots",
                        yoke=int(i),
                        yoke_uid=f"{split_name}/{seed}/n{n}/y{i}",
                        **m,
                        **size_spacing(m, n),
                    )
                )
    return rows


def verify_split_integrity(man: pd.DataFrame, train_numbers: list[int], ood_numbers: list[int]) -> dict:
    train_set = set(int(x) for x in train_numbers)
    ood_set = set(int(x) for x in ood_numbers)
    if train_set & ood_set:
        raise AssertionError(f"Train and OOD numerosity ranges overlap: {sorted(train_set & ood_set)}")

    if man["image_path"].duplicated().any():
        raise AssertionError("Duplicate image_path detected across dataset manifest")

    split_paths = man.groupby("split")["image_path"].apply(set).to_dict()
    split_yokes = man.groupby("split")["yoke_uid"].apply(set).to_dict()
    split_seeds = man.groupby("split")["seed_tag"].apply(set).to_dict()
    splits = list(split_paths.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            if split_paths[a] & split_paths[b]:
                raise AssertionError(f"Image path overlap between splits {a} and {b}")
            if split_yokes[a] & split_yokes[b]:
                raise AssertionError(f"Yoke overlap between splits {a} and {b}")
            if split_seeds[a] & split_seeds[b]:
                raise AssertionError(f"Seed tag overlap between splits {a} and {b}")

    for sp in ("train_mixed", "train_random", "val", "id_test"):
        sub = man[man["split"] == sp]
        if sub.empty:
            continue
        nums = set(sub["number"].astype(int).tolist())
        if nums & ood_set:
            raise AssertionError(f"OOD numbers {sorted(nums & ood_set)} leaked into split {sp}")
        if not nums.issubset(train_set):
            raise AssertionError(f"Unexpected numbers {sorted(nums - train_set)} in split {sp}")

    ood_sub = man[man["split"] == "ood_test"]
    if not ood_sub.empty:
        nums = set(ood_sub["number"].astype(int).tolist())
        if nums & train_set:
            raise AssertionError(f"Train numbers {sorted(nums & train_set)} leaked into ood_test")
        if not nums.issubset(ood_set):
            raise AssertionError(f"Unexpected numbers {sorted(nums - ood_set)} in ood_test")

    summary = {}
    for sp, g in man.groupby("split"):
        summary[sp] = dict(
            n_images=int(len(g)),
            n_min=int(g["number"].min()),
            n_max=int(g["number"].max()),
            arrangements=sorted(g["arrangement"].dropna().unique().tolist()),
            n_unique_yokes=int(g["yoke_uid"].nunique()),
        )
    return summary


def build_developmental_datasets(cfg: dict, force: bool = False) -> pd.DataFrame:
    out_dir = stimuli_dir(cfg)
    rd = run_dir(cfg)
    stim_man = out_dir / "manifest.csv"
    run_man = rd / "manifest.csv"
    params_path = out_dir / "params.json"
    dcfg = cfg["developmental"]
    sc = cfg["stimuli"]
    sig = json.dumps(
        dict(seed=cfg["seed"], image_size=cfg["image_size"], stimuli=sc, developmental=dcfg),
        sort_keys=True,
    )
    if stim_man.exists() and params_path.exists() and not force:
        if params_path.read_text() == sig:
            df = pd.read_csv(stim_man)
            verify_split_integrity(df, dcfg["train_numbers"], dcfg["ood_numbers"])
            df.to_csv(run_man, index=False)
            print(f"[dev-data] reusing {rel(stim_man)} ({len(df)} images)")
            return df

    seed = int(cfg["seed"])
    size = int(cfg["image_size"])
    jit = sc["jitter"]
    asp = float(jit.get("grid_max_aspect", 2.0))
    gs = list(sc.get("group_sizes", [2, 3, 4, 5]))
    train_nums = [int(x) for x in dcfg["train_numbers"]]
    ood_nums = [int(x) for x in dcfg["ood_numbers"]]
    regimes = list(dcfg.get("regimes", ["mixed", "random_only"]))

    rows = []
    if "mixed" in regimes:
        rows.extend(
            _build_train_split(
                "train_mixed", train_nums, int(dcfg["train_per_count"]), gs, False, seed, size, jit, asp, out_dir
            )
        )
    if "random_only" in regimes:
        rows.extend(
            _build_train_split(
                "train_random", train_nums, int(dcfg["train_per_count"]), gs, True, seed, size, jit, asp, out_dir
            )
        )
    rows.extend(
        _build_matched_split("val", train_nums, int(dcfg["val_per_cell"]), gs, seed, size, jit, asp, out_dir)
    )
    rows.extend(
        _build_matched_split("id_test", train_nums, int(dcfg["eval_per_cell"]), gs, seed, size, jit, asp, out_dir)
    )
    rows.extend(
        _build_matched_split("ood_test", ood_nums, int(dcfg["eval_per_cell"]), gs, seed, size, jit, asp, out_dir)
    )
    fac = sc.get("factorial") or {}
    if fac.get("totals") and fac.get("group_sizes"):
        rows.extend(
            _build_factorial_split(
                "factorial",
                [int(x) for x in fac["totals"]],
                [int(x) for x in fac["group_sizes"]],
                int(fac.get("per_cell", dcfg["eval_per_cell"])),
                seed,
                size,
                jit,
                asp,
                out_dir,
            )
        )

    df = pd.DataFrame(rows)
    for c in ["variant", "scene_id", "set_number", "symbol_number", "distractor_number", "grid_rows", "grid_cols"]:
        if c not in df:
            df[c] = pd.NA
    summary = verify_split_integrity(df, train_nums, ood_nums)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_man.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(stim_man, index=False)
    params_path.write_text(sig)
    df.to_csv(run_man, index=False)
    (rd / "split_manifest.json").write_text(json.dumps(summary, indent=2))
    print(f"[dev-data] wrote {len(df)} images -> {rel(run_man)}")
    for sp, info in summary.items():
        print(f"  {sp:14s}: n={info['n_images']:5d} counts=[{info['n_min']}..{info['n_max']}] arrs={info['arrangements']}")
    return df
