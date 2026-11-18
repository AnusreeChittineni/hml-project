"""Count-trained CNN (nDNN-like, after Mistry et al. 2023): ImageNet ResNet-18 fine-tuned to
classify counts on RANDOM arrangements only. Tests whether explicit count training changes
number structure, and whether a counter that never saw groups/grids benefits from them.

Training images are generated fresh, with a different seed from the test stimuli, and mix item
types (area-controlled dots, perimeter-controlled dots, random shapes, clip art) so that no
single non-numerical cue predicts the count.
"""
from __future__ import annotations

import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from ..config import ROOT, rel
from ..stimuli.sets import render_set
from .registry import IMAGENET


def counter_path(cfg) -> "Path":
    # per run: a smoke-run checkpoint must never be picked up by the full run
    return ROOT / "data" / "models" / cfg["run_name"] / f"{cfg['train_counter'].get('name', 'resnet18_count')}.pt"


def train_counter(cfg: dict, force: bool = False):
    tc = cfg["train_counter"]
    out = counter_path(cfg)
    if out.exists() and not force:
        print(f"[train] reusing {rel(out)}")
        return out
    import torchvision.models as tvm

    max_n = int(tc.get("max_count", max(cfg["numbers"])))
    items = tc.get("items", ["dots_area", "dots_perim", "shapes_random", "clipart"])
    rng = random.Random(cfg["seed"] + 1000)
    torch.manual_seed(cfg["seed"])
    n_train, n_val = tc.get("n_train", 3000), tc.get("n_val", 600)
    mean = torch.tensor(IMAGENET[0]).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET[1]).view(1, 3, 1, 1)

    def make(k):
        X = np.zeros((k, 224, 224, 3), np.uint8)
        y = np.zeros(k, np.int64)
        for i in tqdm(range(k), desc="render training arrays"):
            n = rng.randint(1, max_n)
            X[i] = np.asarray(render_set(rng.choice(items), n, rng)[0])
            y[i] = n - 1
        return torch.from_numpy(X), torch.from_numpy(y)

    Xtr, ytr = make(n_train)
    Xva, yva = make(n_val)
    prep = lambda xb: (xb.permute(0, 3, 1, 2).float() / 255 - mean) / std

    net = tvm.resnet18(weights="DEFAULT")
    net.fc = nn.Linear(net.fc.in_features, max_n)
    opt = torch.optim.AdamW(net.parameters(), lr=tc.get("lr", 3e-4), weight_decay=1e-4)
    bs, epochs = tc.get("batch_size", 32), tc.get("epochs", 3)
    log = []
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n_train)
        tot = 0.0
        for b in tqdm(range(0, n_train, bs), desc=f"epoch {ep + 1}/{epochs}"):
            idx = perm[b:b + bs]
            x = prep(Xtr[idx])
            if torch.rand(1) < 0.5:
                x = x.flip(3)
            loss = nn.functional.cross_entropy(net(x), ytr[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(prep(Xva[b:b + 64])).argmax(1) for b in range(0, n_val, 64)])
        acc = (pred == yva).float().mean().item()
        mae = (pred - yva).abs().float().mean().item()
        log.append(dict(epoch=ep + 1, train_loss=tot / n_train, val_exact_acc=acc, val_mae=mae))
        print(f"[train] epoch {ep + 1}: loss {tot / n_train:.3f}  val exact {acc:.3f}  MAE {mae:.2f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "n_classes": max_n, "items": items, "log": log}, out)
    out.with_suffix(".json").write_text(json.dumps(dict(log=log, seconds=round(time.time() - t0), n_train=n_train,
                                                        max_count=max_n, items=items), indent=1))
    print(f"[train] saved {rel(out)}")
    return out
