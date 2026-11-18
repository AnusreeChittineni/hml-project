"""Config loading and shared paths/helpers."""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

NUMBER_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty",
]

DEFAULTS = {
    "run_name": "default",
    "seed": 0,
    "image_size": 224,
    "numbers": list(range(1, 10)),
    "stimuli": {
        "per_number": 40,
        "sets": ["dots_area", "dots_perim", "shapes_mixed", "shapes_random", "clipart"],
        "symbols": ["digit", "word"],
        "scenes": {
            "per_cell": 8,
            "types": ["congruent", "incongruent", "set_only", "symbol_only", "multi_category"],
        },
    },
    "datasets": {},
    "models": [],
    "extract": {"batch_size": 32, "device": "auto", "dtype": "float16"},
    "analysis": {
        "min_per_number": 4,
        "min_numbers": 4,
        "max_images_rsa": 400,
        "probe_folds": 5,
        "probe_pca": 0,
        "probe_train_unit": "set/clipart",
        "digit_probe_train_unit": "digit/rendered",
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, cfg)
    cfg["_path"] = str(path)
    return cfg


def run_dir(cfg: dict) -> Path:
    d = ROOT / "results" / cfg["run_name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def stimuli_dir(cfg: dict) -> Path:
    return ROOT / "data" / "stimuli" / cfg["run_name"]


def external_dir(name: str) -> Path:
    d = ROOT / "data" / "external" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def rel(p: Path) -> str:
    """Path relative to project root, POSIX style (portable manifests)."""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).resolve().as_posix()


def resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def number_word(n: int) -> str:
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else str(n)
