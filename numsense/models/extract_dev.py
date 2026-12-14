from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet50
from tqdm import tqdm

from ..config import rel, run_dir
from .extract import ImageSet, _device
from .registry import IMAGENET, _pool
from .train_scratch import compute_state_dict_hash, load_scratch_checkpoint, model_ckpt_dir

DEFAULT_LAYERS = ["conv1", "layer1", "layer2", "layer3", "layer4", "avgpool"]


def eval_subset(man: pd.DataFrame) -> pd.DataFrame:
    sub = man[man["split"].isin(["id_test", "ood_test", "factorial"])].copy()
    return sub.reset_index(drop=True)


def _eval_signature(condition: str, tag: str, ckpt_hash: str, layers: list[str], pool: int,
                    image_size: int, dtype_str: str, eval_paths: list[str], seed: int) -> str:
    payload = json.dumps(
        dict(
            condition=condition,
            tag=tag,
            ckpt_hash=ckpt_hash,
            layers=layers,
            pool=pool,
            image_size=image_size,
            dtype=dtype_str,
            seed=seed,
            eval_paths=eval_paths,
        ),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _attach_hooks(net: nn.Module, layers: list[str], pool: int):
    buf = {}
    mods = dict(net.named_modules())
    handles = []
    for ln in layers:
        if ln not in mods:
            raise KeyError(f"Layer {ln} not found on model")

        def make_hook(name):
            def fn(_m, _i, out):
                buf[name] = _pool(out, pool)
            return fn

        handles.append(mods[ln].register_forward_hook(make_hook(ln)))
    return buf, handles


@torch.no_grad()
def _run_extraction(net: nn.Module, ds: ImageSet, layers: list[str], pool: int,
                    device: torch.device, batch_size: int, num_workers: int,
                    dtype: np.dtype, has_reg_head: bool, desc: str) -> dict[str, np.ndarray]:
    net.eval().to(device)
    buf, handles = _attach_hooks(net, layers, pool)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    feats = {ln: [] for ln in layers}
    preds = []
    try:
        for xb in tqdm(dl, desc=desc):
            buf.clear()
            out = net(xb.to(device))
            for ln in layers:
                feats[ln].append(buf[ln].float().cpu().numpy())
            if has_reg_head:
                preds.append(out.squeeze(-1).float().cpu().numpy())
    finally:
        for h in handles:
            h.remove()
    arrays = {f"L::{ln}": np.concatenate(v).astype(dtype) for ln, v in feats.items()}
    if has_reg_head:
        arrays["pred_log"] = np.concatenate(preds).astype(np.float64)
    bad = [k for k, v in arrays.items() if not np.isfinite(v).all()]
    if bad:
        raise FloatingPointError(f"Non-finite values in {desc}: {bad}")
    return arrays


def _list_checkpoints(cfg: dict, regime: str) -> list[tuple[str, int, bool, Path]]:
    ckpt_dir = model_ckpt_dir(cfg, regime)
    if not ckpt_dir.exists():
        return []
    ep_paths = sorted(ckpt_dir.glob("epoch_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    items = []
    seen_epochs = set()
    for p in ep_paths:
        ep = int(p.stem.split("_")[1])
        seen_epochs.add(ep)
        items.append((f"ep{ep}", ep, False, p))
    best_p = ckpt_dir / "best_val.pt"
    if best_p.exists():
        ck_best = torch.load(best_p, map_location="cpu", weights_only=False)
        best_ep = int(ck_best["epoch"])
        items.append(("best_val", best_ep, True, best_p))
    return items


def extract_developmental(cfg: dict, man: pd.DataFrame, force: bool = False,
                          regimes: list[str] | None = None,
                          include_imagenet: bool = True) -> Path:
    rd = run_dir(cfg)
    fdir = rd / "features_dev"
    fdir.mkdir(parents=True, exist_ok=True)
    eval_df = eval_subset(man)
    if eval_df.empty:
        raise ValueError("Evaluation subset (id_test, ood_test, factorial) is empty")
    eval_df.to_csv(fdir / "eval_manifest.csv", index=False)
    eval_paths = eval_df["image_path"].tolist()

    dcfg = cfg["developmental"]
    ecfg = cfg["extract"]
    layers = list(dcfg.get("layers", DEFAULT_LAYERS))
    pool = int(dcfg.get("pool", 2))
    image_size = int(cfg["image_size"])
    dtype_str = str(ecfg.get("dtype", "float32"))
    dtype = np.float16 if dtype_str == "float16" else np.float32
    batch_size = int(ecfg.get("batch_size", 64))
    num_workers = int(ecfg.get("num_workers", 0))
    device = _device(ecfg.get("device", "auto"))
    seed = int(cfg["seed"])
    mean, std = IMAGENET
    ds = ImageSet(eval_paths, image_size, mean, std)

    index_rows = []
    want_regimes = regimes or list(dcfg.get("regimes", ["mixed", "random_only"]))

    if include_imagenet:
        cond = "imagenet"
        tag = "pretrained"
        ckpt_hash = "torchvision_resnet50_default"
        sig = _eval_signature(cond, tag, ckpt_hash, layers, pool, image_size, dtype_str, eval_paths, seed)
        npz_p = fdir / f"{cond}.npz"
        meta_p = fdir / f"{cond}.json"
        cached = False
        if npz_p.exists() and meta_p.exists() and not force:
            m = json.loads(meta_p.read_text())
            if m.get("sig") == sig and m.get("ckpt_hash") == ckpt_hash and m.get("n_rows") == len(eval_df):
                cached = True
                print(f"[dev-extract] {cond}: cached")
        if not cached:
            t0 = time.time()
            net = resnet50(weights="DEFAULT")
            arrays = _run_extraction(net, ds, layers, pool, device, batch_size, num_workers,
                                     dtype, has_reg_head=False, desc=f"extract {cond} [{device}]")
            np.savez_compressed(npz_p, **arrays)
            meta = dict(
                condition=cond,
                regime="imagenet",
                tag=tag,
                epoch=-1,
                is_best_val=False,
                untrained=False,
                pretrained=True,
                seed=seed,
                ckpt_hash=ckpt_hash,
                layers=layers,
                pool=pool,
                n_rows=len(eval_df),
                sig=sig,
                seconds=round(time.time() - t0, 2),
            )
            meta_p.write_text(json.dumps(meta, indent=2))
            del net, arrays
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        index_rows.append(json.loads(meta_p.read_text()))

    for regime in want_regimes:
        cond = "scratch_mixed" if regime == "mixed" else "scratch_random"
        ckpts = _list_checkpoints(cfg, regime)
        if not ckpts:
            print(f"[dev-extract] WARNING: no checkpoints found for regime={regime}")
            continue
        for tag, ep, is_best, ck_path in ckpts:
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            ckpt_hash = ck.get("ckpt_hash") or compute_state_dict_hash(ck["model_state_dict"])
            sig = _eval_signature(cond, tag, ckpt_hash, layers, pool, image_size, dtype_str, eval_paths, seed)
            npz_p = fdir / f"{cond}__{tag}.npz"
            meta_p = fdir / f"{cond}__{tag}.json"
            cached = False
            if npz_p.exists() and meta_p.exists() and not force:
                m = json.loads(meta_p.read_text())
                if m.get("sig") == sig and m.get("ckpt_hash") == ckpt_hash and m.get("n_rows") == len(eval_df):
                    cached = True
                    print(f"[dev-extract] {cond}__{tag}: cached")
            if not cached:
                t0 = time.time()
                net, ck_loaded = load_scratch_checkpoint(ck_path, device="cpu")
                arrays = _run_extraction(net, ds, layers, pool, device, batch_size, num_workers,
                                         dtype, has_reg_head=True, desc=f"extract {cond} {tag} [{device}]")
                np.savez_compressed(npz_p, **arrays)
                meta = dict(
                    condition=cond,
                    regime=regime,
                    tag=tag,
                    epoch=int(ep),
                    is_best_val=bool(is_best),
                    is_final=bool(ep == int(ck_loaded.get("total_epochs", -1)) and not is_best),
                    untrained=bool(ep == 0 and not is_best),
                    pretrained=False,
                    seed=seed,
                    init_seed=int(ck_loaded.get("init_seed", seed)),
                    ckpt_path=rel(ck_path),
                    ckpt_hash=ckpt_hash,
                    layers=layers,
                    pool=pool,
                    n_rows=len(eval_df),
                    sig=sig,
                    seconds=round(time.time() - t0, 2),
                )
                meta_p.write_text(json.dumps(meta, indent=2))
                del net, ck_loaded, arrays
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            index_rows.append(json.loads(meta_p.read_text()))

    pd.DataFrame(index_rows).to_csv(fdir / "index.csv", index=False)
    print(f"[dev-extract] indexed {len(index_rows)} checkpoint feature sets -> {rel(fdir)}")
    return fdir
