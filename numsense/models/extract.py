"""Run every model over the manifest and cache layer activations (+ CLIP zero-shot answers).

Output: results/<run>/features/<model_key>.npz with
  L::<layer>     (N, D) activations, row-aligned with results/<run>/manifest.csv
  zs_pred        (N,) CLIP zero-shot count answer (-1 where not applicable)
  text::<kind>   (K, D) CLIP text embeddings for numbers 1..K ("3", "three", "three objects")
"""
from __future__ import annotations

import gc
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..config import number_word, rel, resolve, run_dir
from .registry import SPECS, Encoder, model_key

PAD = (124, 116, 104)


def letterbox(img: Image.Image, size: int) -> Image.Image:
    """Resize keeping aspect ratio and pad to a square. No cropping, so no objects are cut off."""
    img = img.convert("RGB")
    w, h = img.size
    if (w, h) == (size, size):
        return img
    s = size / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), PAD)
    canvas.paste(img, ((size - img.size[0]) // 2, (size - img.size[1]) // 2))
    return canvas


class ImageSet(Dataset):
    def __init__(self, paths, size, mean, std):
        self.paths, self.size = list(paths), size
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = letterbox(Image.open(resolve(self.paths[i])), self.size)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return (x - self.mean) / self.std


def _device(pref: str) -> torch.device:
    if pref == "auto":
        if torch.cuda.is_available():
            try:  # the GPU may be too old for this PyTorch build (e.g. V100 with recent wheels)
                torch.nn.functional.conv2d(torch.ones(1, 1, 4, 4, device="cuda"), torch.ones(1, 1, 2, 2, device="cuda"))
                return torch.device("cuda")
            except RuntimeError as e:
                print(f"[extract] WARNING: GPU {torch.cuda.get_device_name()} unusable, running on CPU: {e}")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def _zero_shot(enc: Encoder, man: pd.DataFrame, img_emb: np.ndarray, device) -> tuple[np.ndarray, dict]:
    """CLIP zero-shot counting: pick k maximising sim(image, prompt(k))."""
    nmax = int(min(50, max(10, man["number"].max())))
    ks = list(range(1, nmax + 1))
    img = torch.from_numpy(img_emb).float()
    img = img / img.norm(dim=1, keepdim=True)
    pred = np.full(len(man), -1, dtype=np.int32)
    cache = {}

    def prompts_for(row):
        if row["format"] in ("digit", "word"):
            return ("__symbol__", [f'the number "{k}"' for k in ks])
        cat = str(row.get("category") or "objects")
        cat = cat if cat not in ("nan", "symbol") else "objects"
        return (cat, [f"a photo of {number_word(k)} {cat}." for k in ks])

    for i, row in man.iterrows():
        v = row.get("variant")
        if isinstance(v, str) and v != "full":
            continue
        key, prompts = prompts_for(row)
        if key not in cache:
            t = enc.encode_text(prompts, device).float().cpu()
            cache[key] = t / t.norm(dim=1, keepdim=True)
        pred[i] = ks[int((cache[key] @ img[i]).argmax())]
    texts = {}
    for kind, fmt in (("digit", "{k}"), ("word", "{w}"), ("objects", "{w} objects")):
        t = enc.encode_text([fmt.format(k=k, w=number_word(k)) for k in ks], device).float().cpu().numpy()
        texts[f"text::{kind}"] = t
    texts["text_numbers"] = np.array(ks)
    return pred, texts


def _resolve_ckpt(cfg: dict, m: dict) -> tuple[str | None, str | None]:
    kind = SPECS[m["name"]]["kind"]
    if kind == "tv_ckpt":
        from .train import counter_path

        p = resolve(m.get("ckpt") or str(counter_path(cfg)))
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None
        return str(p), h
    if kind == "scratch_ckpt":
        from .registry import checkpoint_hash_for_model, resolve_scratch_ckpt

        p = resolve_scratch_ckpt(m, cfg["seed"])
        h = checkpoint_hash_for_model(p)
        return str(p), h
    return None, None


def _signature(cfg: dict, m: dict, man: pd.DataFrame, ckpt_hash: str | None = None) -> str:
    """Changes whenever the images, the seed or the readout of this model change."""
    s = json.dumps([m, cfg["seed"], cfg["image_size"], cfg["stimuli"], cfg["extract"].get("dtype"),
                    ckpt_hash, man["image_path"].tolist()], sort_keys=True, default=str)
    return hashlib.md5(s.encode()).hexdigest()


def extract_all(cfg: dict, man: pd.DataFrame, force: bool = False) -> None:
    out_dir = run_dir(cfg) / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    ecfg = cfg["extract"]
    device = _device(ecfg.get("device", "auto"))
    dtype = np.float16 if ecfg.get("dtype", "float16") == "float16" else np.float32
    sig = man["image_path"].tolist()
    for m in cfg["models"]:
        key = model_key(m)
        path = out_dir / f"{key}.npz"
        meta_p = out_dir / f"{key}.json"
        ckpt, ckpt_hash = _resolve_ckpt(cfg, m)
        cur_sig = _signature(cfg, m, man, ckpt_hash=ckpt_hash)
        if path.exists() and meta_p.exists() and not force:
            meta = json.loads(meta_p.read_text())
            if meta.get("n_rows") == len(man) and meta.get("first_last") == [sig[0], sig[-1]] \
                    and meta.get("ckpt_hash") == ckpt_hash \
                    and meta.get("sig", cur_sig) == cur_sig:
                print(f"[extract] {key}: cached")
                continue
        t0 = time.time()
        kw = {}
        if SPECS[m["name"]]["kind"] == "scratch_ckpt":
            spec = SPECS[m["name"]]
            kw = dict(
                expected_regime=m.get("regime", spec.get("regime")),
                expected_epoch=int(m.get("epoch", spec.get("default_epoch", 30))),
                expected_seed=int(m.get("ckpt_seed", cfg["seed"])),
            )
        enc = Encoder(m["name"], m.get("untrained", False), cfg["seed"], ckpt=ckpt,
                      layers=m.get("layers"), pool=m.get("pool", 1), **kw).to(device)
        ds = ImageSet(man["image_path"], cfg["image_size"], enc.mean, enc.std)
        dl = DataLoader(ds, batch_size=ecfg.get("batch_size", 32), num_workers=ecfg.get("num_workers", 0))
        feats = {ln: [] for ln in enc.layers}
        for x in tqdm(dl, desc=f"extract {key} [{device}]"):
            out = enc(x.to(device))
            for ln in enc.layers:
                feats[ln].append(out[ln].float().cpu().numpy())
        arrays = {f"L::{ln}": np.concatenate(v).astype(dtype) for ln, v in feats.items()}
        if enc.has_text:
            zs, texts = _zero_shot(enc, man.reset_index(drop=True), arrays["L::embed"].astype(np.float32), device)
            arrays["zs_pred"] = zs
            arrays.update(texts)
        bad = [k for k, v in arrays.items() if k.startswith("L::") and not np.isfinite(v).all()]
        if bad:
            raise FloatingPointError(f"{key}: non-finite activations in {bad}; set extract.dtype: float32")
        np.savez_compressed(path, **arrays)
        meta_p.write_text(json.dumps(dict(model=m["name"], key=key, family=enc.family, untrained=bool(m.get("untrained")),
                                          layers=enc.layers, n_rows=len(man), ckpt_hash=ckpt_hash, ckpt_path=rel(resolve(ckpt)) if ckpt else None,
                                          sig=cur_sig, first_last=[sig[0], sig[-1]],
                                          seconds=round(time.time() - t0, 1)), indent=1))
        print(f"[extract] {key}: {len(man)} images x {len(enc.layers)} layers in {time.time() - t0:.0f}s -> {rel(path)}")
        del enc, feats, arrays, dl, ds
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
