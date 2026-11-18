"""Generative VLM counting: plain "how many?" vs. "count by groups" prompts (H5).

Any Hugging Face image-text-to-text chat model works (Qwen2-VL, Qwen2.5-VL, SmolVLM, ...).
Runs on a balanced subset: item x arrangement x count, at the counts all arrangements share.
Answers are appended to results/<run>/vlm_<model>.csv as they come in, so a stopped run resumes.
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from ..config import NUMBER_WORDS, rel, resolve, run_dir

PROMPTS = {
    "plain": "How many {cat} are in this image? Reply with just the number.",
    "groups": ("Count the {cat} in this image by grouping them: first say how many groups or rows there are "
               "and how many {cat} are in each, then combine them. End with 'Answer: <number>'."),
}
_WORDS = {w: i for i, w in enumerate(NUMBER_WORDS)}


def parse_count(text: str) -> int:
    m = re.search(r"answer\s*[:\-]?\s*\**\s*(\d+)", text, re.I)
    if m:
        return int(m.group(1))
    nums = re.findall(r"\d+", text)
    if nums:
        return int(nums[-1])
    words = [w for w in re.findall(r"[a-z]+", text.lower()) if w in _WORDS]
    return _WORDS[words[-1]] if words else -1


def vlm_subset(man: pd.DataFrame, vcfg: dict, seed: int) -> pd.DataFrame:
    from ..analysis.grouping import matched_counts

    syn = man[(man["source"] == "synthetic") & (man["format"] == "set") & man["arrangement"].isin(["random", "groups", "grid"])]
    parts = []
    for item, d in syn.groupby("item"):
        counts = matched_counts(d, ["random", "groups", "grid"], 1)
        if vcfg.get("counts"):
            counts = [c for c in counts if c in vcfg["counts"]]
        d = d[d["number"].isin(counts)]
        for _, g in d.groupby(["arrangement", "number"]):
            parts.append(g.sample(min(len(g), vcfg.get("per_cell", 2)), random_state=seed))
    return pd.concat(parts) if parts else syn.iloc[:0]


def run_vlm(cfg: dict, man: pd.DataFrame) -> None:
    vcfg = cfg.get("vlm") or {}
    if not vcfg.get("enabled"):
        return
    from transformers import AutoModelForImageTextToText, AutoProcessor

    sub = vlm_subset(man, vcfg, cfg["seed"])
    for hf_id in vcfg.get("models", []):
        out = run_dir(cfg) / f"vlm_{hf_id.split('/')[-1]}.csv"
        done = set()
        if out.exists():
            prev = pd.read_csv(out)
            done = set(zip(prev["image_path"], prev["prompt"]))
        todo = [(r, p) for r in sub.to_dict("records") for p in vcfg.get("prompts", list(PROMPTS))
                if (r["image_path"], p) not in done]
        if not todo:
            print(f"[vlm] {hf_id}: cached ({rel(out)})")
            continue
        print(f"[vlm] {hf_id}: {len(todo)} queries ...")
        proc = AutoProcessor.from_pretrained(hf_id)
        model = AutoModelForImageTextToText.from_pretrained(hf_id, dtype=getattr(torch, vcfg.get("dtype", "bfloat16"))).eval()
        for r, p in tqdm(todo, desc=f"vlm {hf_id.split('/')[-1]}"):
            cat = r.get("category") if isinstance(r.get("category"), str) else "objects"
            text = PROMPTS[p].format(cat=cat)
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
            chat = proc.apply_chat_template(msgs, add_generation_prompt=True)
            img = Image.open(resolve(r["image_path"])).convert("RGB")
            inputs = proc(text=[chat], images=[img], return_tensors="pt")
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=vcfg.get("max_new_tokens", 96), do_sample=False)
            reply = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            row = dict(model=hf_id, image_path=r["image_path"], item=r["item"], arrangement=r["arrangement"],
                       number=int(r["number"]), group_size=r.get("group_size"), prompt=p, reply=reply,
                       pred=parse_count(reply), seconds=round(time.time() - t0, 2))
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        del model


def summarize_vlm(cfg: dict) -> pd.DataFrame:
    rows = []
    for f in sorted(run_dir(cfg).glob("vlm_*.csv")):
        d = pd.read_csv(f)
        for (m, item, a, p), g in d.groupby(["model", "item", "arrangement", "prompt"]):
            ok = g["pred"] >= 0
            rows.append(dict(model=m, item=item, arrangement=a, prompt=p, n=len(g), parsed=float(ok.mean()),
                             exact_acc=float((g["pred"] == g["number"]).mean()),
                             mae=float((g.loc[ok, "pred"] - g.loc[ok, "number"]).abs().mean()) if ok.any() else np.nan,
                             tol2_acc=float(((g["pred"] - g["number"]).abs() <= 2).mean())))
    return pd.DataFrame(rows)
