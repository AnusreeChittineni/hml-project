"""CLI.

  python -m numsense stimuli  -c configs/default.yaml   # render synthetic stimuli
  python -m numsense data     -c configs/default.yaml   # download / convert real datasets
  python -m numsense extract  -c configs/default.yaml   # cache layer activations per model
  python -m numsense analyze  -c configs/default.yaml   # tables, figures, report.md
  python -m numsense all      -c configs/default.yaml   # everything, for one seed
  python -m numsense prefetch -c configs/default.yaml   # download weights + photos only (login node)
  python -m numsense aggregate -c configs/default.yaml  # hypothesis tests across seeds + photos
  python -m numsense preview  -c configs/default.yaml   # contact sheet of stimuli per unit
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .config import load_config, rel, run_dir, seed_everything


def build_manifest(cfg, force=False) -> pd.DataFrame:
    from .datasets import fetch_all
    from .stimuli.build import build_synthetic

    parts = [build_synthetic(cfg, force)]
    parts = [p for p in parts if not p.empty]
    ext = fetch_all(cfg, force)
    if not ext.empty:
        parts.append(ext)
    man = pd.concat(parts, ignore_index=True)
    for c in ["variant", "scene_id", "set_number", "symbol_number", "distractor_number", "category",
              "item", "arrangement", "group_size", "n_groups"]:
        if c not in man:
            man[c] = pd.NA
    man["number"] = man["number"].astype(int)
    # sets in natural datasets: set_number = number (keeps scene code uniform)
    man.loc[man["format"] == "set", "set_number"] = man.loc[man["format"] == "set", "number"]
    path = run_dir(cfg) / "manifest.csv"
    man.to_csv(path, index=False)
    print(f"[manifest] {len(man)} rows -> {rel(path)}")
    print(man.groupby("unit")["number"].agg(["count", "min", "max"]).to_string())
    return man


def load_manifest(cfg) -> pd.DataFrame:
    p = run_dir(cfg) / "manifest.csv"
    if not p.exists():
        raise SystemExit("no manifest yet: run `python -m numsense data` (or `all`) first")
    return pd.read_csv(p)


def preview(cfg, man, per_unit=8):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from .config import resolve

    units = sorted(man["unit"].unique())
    fig, axes = plt.subplots(len(units), per_unit, figsize=(per_unit * 1.3, len(units) * 1.4), squeeze=False)
    for r, u in enumerate(units):
        sub = man[(man["unit"] == u) & (man["variant"].isna() | (man["variant"] == "full"))]
        sub = sub.sample(min(per_unit, len(sub)), random_state=0).sort_values("number")
        for c in range(per_unit):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(sub):
                row = sub.iloc[c]
                ax.imshow(Image.open(resolve(row["image_path"])).convert("RGB"))
                ax.set_title(f"n={row['number']}" + (f" / sym={int(row['symbol_number'])}" if pd.notna(row.get("symbol_number")) and row["format"] == "scene" else ""), fontsize=6)
        axes[r][0].text(-0.1, 0.5, u, transform=axes[r][0].transAxes, ha="right", va="center", fontsize=7)
    fig.tight_layout()
    out = run_dir(cfg) / "stimuli_preview.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"[preview] {rel(out)}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="numsense")
    ap.add_argument("cmd", choices=["stimuli", "data", "train-counter", "extract", "vlm", "analyze", "all", "preview",
                                    "prefetch", "aggregate", "list-models", "combine-models", "publish-models",
                                    "dev-data", "dev-train", "dev-extract", "dev-analyze", "dev-ood", "dev-aggregate", "dev-all"])
    ap.add_argument("-c", "--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, default=None, help="replicate to run (configs with n_seeds)")
    ap.add_argument("--model", default=None,
                    help="only these models (comma-separated keys, e.g. resnet50,resnet50__untrained)")
    ap.add_argument("--regime", default=None,
                    help="developmental training regimes (comma-separated: mixed,random_only)")
    ap.add_argument("--no-resume", action="store_true", help="do not resume developmental training from last checkpoint")
    ap.add_argument("--force", action="store_true", help="rebuild cached stimuli / features")
    ap.add_argument("--keep-awake", action="store_true",
                    help="Windows: block idle sleep while this process runs (released automatically on exit)")
    a = ap.parse_args(argv)
    if a.keep_awake and sys.platform == "win32":
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    cfg = load_config(a.config, a.seed)
    seed_everything(cfg["seed"])
    from .models.registry import model_key

    if a.cmd == "list-models":  # one key per line, for SLURM arrays
        print("\n".join(model_key(m) for m in cfg["models"]))
        return
    if a.model:
        want = a.model.split(",")
        keys = [model_key(m) for m in cfg["models"]]
        if set(want) - set(keys):
            raise SystemExit(f"--model {sorted(set(want) - set(keys))} not in {a.config}; choose from {keys}")
        cfg["models"] = [m for m in cfg["models"] if model_key(m) in want]
        cfg["_model_subset"] = True
    if a.cmd == "prefetch":
        from .datasets import fetch_all
        from .models.registry import SPECS, Encoder

        for m in cfg["models"]:
            if not m.get("untrained") and SPECS[m["name"]]["kind"] != "scratch_ckpt":
                Encoder(m["name"], layers=m.get("layers"))
                print(f"[prefetch] {m['name']} weights ready")
        fetch_all(cfg, a.force)
        return
    if a.cmd == "combine-models":
        from .analysis.aggregate import aggregate, ensure_models_archive_unpacked

        ensure_models_archive_unpacked()
        aggregate(cfg)
        return
    if a.cmd == "publish-models":
        from .analysis.aggregate import publish_model_comparison
        from .config import ROOT

        out_dir = publish_model_comparison(ROOT / "results" / cfg["base_run_name"], force=a.force)
        print(f"[publish] published model comparison -> {rel(out_dir)}")
        return
    is_dev = cfg["analysis"].get("suite") == "developmental" or a.cmd.startswith("dev-")
    regimes = a.regime.split(",") if a.regime else None
    if a.cmd == "dev-aggregate" or (a.cmd == "aggregate" and is_dev):
        from .analysis.dev_aggregate import aggregate_developmental

        aggregate_developmental(cfg)
        return
    if is_dev:
        from .analysis.developmental import run_developmental_analysis
        from .analysis.generalization import run_generalization_analysis
        from .models.extract_dev import extract_developmental
        from .models.train_scratch import train_developmental
        from .stimuli.developmental import build_developmental_datasets

        if a.cmd in ("dev-data", "dev-all", "data", "all"):
            man = build_developmental_datasets(cfg, a.force)
        else:
            man = load_manifest(cfg)
        if a.cmd == "preview":
            preview(cfg, man)
        if a.cmd in ("dev-train", "dev-all", "all"):
            train_developmental(cfg, man, force=a.force, regimes=regimes, resume=not a.no_resume)
        if a.cmd in ("dev-extract", "dev-all", "extract", "all"):
            extract_developmental(cfg, man, force=a.force, regimes=regimes)
        if a.cmd in ("dev-analyze", "dev-all", "analyze", "all"):
            run_developmental_analysis(cfg, man)
        if a.cmd in ("dev-ood", "dev-analyze", "dev-all", "analyze", "all"):
            run_generalization_analysis(cfg, man)
        return
    if a.cmd == "aggregate":
        from .analysis.aggregate import aggregate

        aggregate(cfg)
        return
    if a.cmd == "stimuli":
        from .stimuli.build import build_synthetic

        build_synthetic(cfg, a.force)
        return
    if a.cmd in ("data", "all"):
        man = build_manifest(cfg, a.force)
    else:
        man = load_manifest(cfg)
    if a.cmd == "preview":
        preview(cfg, man)
    needs_counter = any(m["name"] == "resnet18_count" for m in cfg["models"])
    if a.cmd == "train-counter" or (a.cmd == "all" and needs_counter):
        from .models.train import train_counter

        train_counter(cfg, a.force and a.cmd == "train-counter")
    if a.cmd in ("extract", "all"):
        from .models.extract import extract_all

        extract_all(cfg, man, a.force)
    if a.cmd in ("vlm", "all"):
        from .models.vlm import run_vlm

        run_vlm(cfg, man)
    if a.cmd in ("analyze", "all"):
        suite = cfg["analysis"].get("suite", "extensions")
        if suite in ("core", "all"):
            from .analysis.groupitizing import run_core

            run_core(cfg, man)
        if suite in ("extensions", "all"):
            from .analysis.run import analyze

            analyze(cfg, man)


if __name__ == "__main__":
    main()
