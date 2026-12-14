"""Model zoo: CNNs, ViTs (supervised + self-supervised) and a multimodal (CLIP) encoder.

Every model maps a batch of 224x224 images to {layer_name: (B, D) array}:
  conv feature maps -> global average pool (or a pool x pool grid, config key `pool`);
  transformer tokens -> CLS token (with pool > 1, also the patch tokens averaged to a pool x pool grid);
  vectors as-is.
Any model can be loaded `untrained` (random init) as an architecture-only baseline.
"""
from __future__ import annotations

import torch
import torch.nn as nn

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP_NORM = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))

SPECS = {
    # ---- CNNs (torchvision, ImageNet-supervised)
    "alexnet": dict(kind="tv", family="CNN", norm=IMAGENET,
                    layers=["features.2", "features.5", "features.12", "classifier.2", "classifier.5", "classifier.6"]),
    "vgg19": dict(kind="tv", family="CNN", norm=IMAGENET,
                  layers=["features.4", "features.9", "features.18", "features.27", "features.36",
                          "classifier.1", "classifier.4", "classifier.6"]),
    # (no "avgpool": layer4 is already global-average-pooled, so it would duplicate layer4)
    "resnet18": dict(kind="tv", family="CNN", norm=IMAGENET, layers=["layer1", "layer2", "layer3", "layer4", "fc"]),
    "resnet50": dict(kind="tv", family="CNN", norm=IMAGENET, layers=["layer1", "layer2", "layer3", "layer4", "fc"]),
    "resnet101": dict(kind="tv", family="CNN", norm=IMAGENET, layers=["layer1", "layer2", "layer3", "layer4", "fc"]),
    # ---- ResNet-50 with other training (same torchvision architecture, weights from the authors)
    # DINO: self-supervised on ImageNet, no labels (Caron et al. 2021). No classifier head, so read avgpool.
    "dino_resnet50": dict(kind="tv_url", base="resnet50", family="CNN-SSL", norm=IMAGENET,
                          url="https://dl.fbaipublicfiles.com/dino/dino_resnet50_pretrain/dino_resnet50_pretrain.pth",
                          layers=["layer1", "layer2", "layer3", "layer4", "avgpool"]),
    # Stylized-ImageNet: shape-biased (Geirhos et al. 2019, model "resnet50_trained_on_SIN")
    "sin_resnet50": dict(kind="tv_url", base="resnet50", family="CNN-shape", norm=IMAGENET,
                         url="https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/"
                             "6f41d2e86fc60566f78de64ecff35cc61eb6436f/resnet50_train_60_epochs-c8e5653e.pth.tar",
                         layers=["layer1", "layer2", "layer3", "layer4", "fc"]),
    # CLIP ResNet-50 image tower (OpenAI weights via open_clip). Slightly modified ResNet-50: 3-conv stem
    # and attention pooling; "avgpool" is mapped to the attention-pooled embedding, "conv1" to the stem.
    "clip_resnet50": dict(kind="openclip", family="VLM-CNN", norm=CLIP_NORM, arch="RN50", pretrained="openai",
                          alias={"conv1": "act3", "avgpool": "attnpool"},
                          layers=["layer1", "layer2", "layer3", "layer4", "avgpool"]),
    # count-trained CNN (nDNN-like): built by `python -m numsense train-counter`
    "resnet18_count": dict(kind="tv_ckpt", base="resnet18", family="CNN-count", norm=IMAGENET,
                           ckpt="data/models/resnet18_count.pt",
                           layers=["layer1", "layer2", "layer3", "layer4", "fc"]),
    "resnet50_num_mixed": dict(
        kind="scratch_ckpt",
        base="resnet50",
        family="CNN-num",
        norm=IMAGENET,
        regime="mixed",
        ckpt_run="developmental",
        default_epoch=30,
        ckpt_template="data/models/{ckpt_run}/seed{seed}/{regime}/epoch_{epoch}.pt",
        layers=["conv1", "layer1", "layer2", "layer3", "layer4", "avgpool"],
    ),
    "resnet50_num_random": dict(
        kind="scratch_ckpt",
        base="resnet50",
        family="CNN-num",
        norm=IMAGENET,
        regime="random_only",
        ckpt_run="developmental",
        default_epoch=30,
        ckpt_template="data/models/{ckpt_run}/seed{seed}/{regime}/epoch_{epoch}.pt",
        layers=["conv1", "layer1", "layer2", "layer3", "layer4", "avgpool"],
    ),
    # ---- ViTs
    "vit_b_16": dict(kind="tv", family="ViT", norm=IMAGENET,
                     layers=[f"encoder.layers.encoder_layer_{i}" for i in (0, 3, 6, 9, 11)] + ["heads"]),
    "dinov2_small": dict(kind="hf_vit", family="ViT-SSL", norm=IMAGENET, hf_id="facebook/dinov2-small",
                         hidden=[1, 3, 6, 9, 12]),
    "dinov2_base": dict(kind="hf_vit", family="ViT-SSL", norm=IMAGENET, hf_id="facebook/dinov2-base",
                        hidden=[1, 3, 6, 9, 12]),
    # ---- multimodal (language-supervised) encoders
    "clip_vit_b32": dict(kind="clip", family="VLM", norm=CLIP_NORM, hf_id="openai/clip-vit-base-patch32",
                         hidden=[1, 3, 6, 9, 12]),
    "clip_vit_b16": dict(kind="clip", family="VLM", norm=CLIP_NORM, hf_id="openai/clip-vit-base-patch16",
                         hidden=[1, 3, 6, 9, 12]),
    "clip_vit_l14": dict(kind="clip", family="VLM", norm=CLIP_NORM, hf_id="openai/clip-vit-large-patch14",
                         hidden=[1, 6, 12, 18, 24]),
}


def model_key(m: dict) -> str:
    return m["name"] + ("__untrained" if m.get("untrained") else "")


def resolve_scratch_ckpt(m: dict, seed: int):
    from ..config import resolve

    spec = SPECS[m["name"]]
    ckpt_run = m.get("ckpt_run", spec.get("ckpt_run", "developmental"))
    regime = m.get("regime", spec["regime"])
    epoch = int(m.get("epoch", spec.get("default_epoch", 30)))
    ckpt_seed = int(m.get("ckpt_seed", seed))
    tmpl = m.get("ckpt") or m.get("ckpt_template") or spec["ckpt_template"]
    rel_or_abs = tmpl.format(ckpt_run=ckpt_run, seed=ckpt_seed, regime=regime, epoch=epoch)
    return resolve(rel_or_abs)


def load_validated_scratch_model(ckpt_path, expected_regime: str | None = None,
                                 expected_epoch: int | None = None,
                                 expected_seed: int | None = None):
    import numpy as np
    import torchvision.models as tvm

    from ..config import resolve
    from .train_scratch import compute_state_dict_hash

    p = resolve(str(ckpt_path))
    if not p.exists():
        raise FileNotFoundError(f"Missing developmental checkpoint: {p}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model_state_dict" not in ck:
        raise ValueError(f"Invalid checkpoint payload in {p}")
    if ck.get("arch") != "resnet50":
        raise ValueError(f"Incompatible architecture in {p}: expected resnet50, got {ck.get('arch')}")
    if ck.get("pretrained") is not False or ck.get("weights_init") != "random":
        raise ValueError(f"Checkpoint {p} is not a from-scratch initialization (pretrained={ck.get('pretrained')}, weights_init={ck.get('weights_init')})")
    if expected_regime is not None and ck.get("regime") != expected_regime:
        raise ValueError(f"Checkpoint regime mismatch in {p}: expected {expected_regime}, got {ck.get('regime')}")
    if expected_epoch is not None and int(ck.get("epoch", -1)) != int(expected_epoch):
        raise ValueError(f"Checkpoint epoch mismatch in {p}: expected {expected_epoch}, got {ck.get('epoch')}")
    if expected_seed is not None and int(ck.get("seed", -1)) != int(expected_seed):
        raise ValueError(f"Checkpoint seed mismatch in {p}: expected {expected_seed}, got {ck.get('seed')}")
    if "norm_mean" in ck and not np.allclose(ck["norm_mean"], IMAGENET[0], atol=1e-5):
        raise ValueError(f"Normalization mean mismatch in {p}: {ck['norm_mean']}")
    if "norm_std" in ck and not np.allclose(ck["norm_std"], IMAGENET[1], atol=1e-5):
        raise ValueError(f"Normalization std mismatch in {p}: {ck['norm_std']}")
    actual_hash = compute_state_dict_hash(ck["model_state_dict"])
    if ck.get("ckpt_hash") and ck["ckpt_hash"] != actual_hash:
        raise ValueError(f"Checkpoint hash mismatch in {p}: expected {ck['ckpt_hash']}, got {actual_hash}")
    net = tvm.resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 1)
    net.load_state_dict(ck["model_state_dict"], strict=True)
    net.eval()
    return net, ck, actual_hash


def checkpoint_hash_for_model(ckpt_path) -> str:
    from ..config import resolve
    from .train_scratch import compute_state_dict_hash

    p = resolve(str(ckpt_path))
    if not p.exists():
        raise FileNotFoundError(f"Missing developmental checkpoint: {p}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model_state_dict" not in ck:
        raise ValueError(f"Invalid checkpoint payload in {p}")
    actual_hash = compute_state_dict_hash(ck["model_state_dict"])
    if ck.get("ckpt_hash") and ck["ckpt_hash"] != actual_hash:
        raise ValueError(f"Checkpoint hash mismatch in {p}: expected {ck['ckpt_hash']}, got {actual_hash}")
    return actual_hash


def _pool(t: torch.Tensor, grid: int = 1) -> torch.Tensor:
    if isinstance(t, (tuple, list)):
        t = t[0]
    if t.dim() == 4:
        if grid > 1 and min(t.shape[2:]) > 1:  # keep a coarse grid x grid layout
            return nn.functional.adaptive_avg_pool2d(t, grid).flatten(1)
        return t.mean(dim=(2, 3))
    if t.dim() == 3:  # (B, tokens, D) with the CLS token first
        cls, patches = t[:, 0], t[:, 1:]
        side = int(round(patches.shape[1] ** 0.5))
        if grid > 1 and side * side == patches.shape[1] and side > 1:
            p = patches.transpose(1, 2).reshape(t.shape[0], t.shape[2], side, side)
            return torch.cat([cls, nn.functional.adaptive_avg_pool2d(p, grid).flatten(1)], dim=1)
        return cls.clone()
    return t.flatten(1).clone()  # clone: later in-place ReLUs would otherwise overwrite it


class Encoder(nn.Module):
    """Uniform wrapper: forward(x) -> dict layer -> (B, D) tensor."""

    def __init__(self, name: str, untrained: bool = False, seed: int = 0, ckpt: str | None = None,
                 layers: list[str] | None = None, pool: int = 1,
                 expected_regime: str | None = None, expected_epoch: int | None = None,
                 expected_seed: int | None = None):
        super().__init__()
        if name not in SPECS:
            raise KeyError(f"unknown model {name}; available: {sorted(SPECS)}")
        self.name, self.untrained, self.spec = name, untrained, SPECS[name]
        self.family = self.spec["family"]
        self.pool = int(pool)
        self.mean, self.std = self.spec["norm"]
        self.ckpt_hash = None
        torch.manual_seed(seed)
        kind = self.spec["kind"]
        if kind in ("tv", "tv_ckpt", "tv_url", "openclip", "scratch_ckpt"):
            import torchvision.models as tvm

            if kind == "tv":
                self.net = getattr(tvm, name)(weights=None if untrained else "DEFAULT")
            elif kind == "tv_url":
                self.net = getattr(tvm, self.spec["base"])(weights=None)
                if not untrained:
                    sd = torch.hub.load_state_dict_from_url(self.spec["url"], map_location="cpu", progress=False)
                    sd = sd.get("state_dict", sd)
                    sd = {k.removeprefix("module."): v for k, v in sd.items()}
                    res = self.net.load_state_dict(sd, strict=False)
                    if [k for k in res.missing_keys if not k.startswith("fc.")] or res.unexpected_keys:
                        raise RuntimeError(f"{name}: weights do not match {self.spec['base']}: {res}")
            elif kind == "openclip":
                import open_clip

                full = open_clip.create_model(self.spec["arch"], pretrained=None if untrained else self.spec["pretrained"])
                self.net = full.visual
                del full
            elif kind == "scratch_ckpt":
                if untrained:
                    raise ValueError(f"{name}: scratch_ckpt requires a trained checkpoint; use resnet50 untrained=True as baseline")
                ckpt_p = ckpt or resolve_scratch_ckpt({"name": name}, seed)
                reg = expected_regime if expected_regime is not None else self.spec.get("regime")
                ep = expected_epoch if expected_epoch is not None else self.spec.get("default_epoch")
                es = expected_seed if expected_seed is not None else seed
                self.net, ck_meta, self.ckpt_hash = load_validated_scratch_model(ckpt_p, reg, ep, es)
                self.ckpt_meta = ck_meta
            else:
                from ..config import resolve

                ck = torch.load(resolve(ckpt or self.spec["ckpt"]), map_location="cpu")
                self.net = getattr(tvm, self.spec["base"])(weights=None)
                self.net.fc = nn.Linear(self.net.fc.in_features, ck["n_classes"])
                if not untrained:
                    self.net.load_state_dict(ck["state_dict"])
            self.layers = list(layers or self.spec["layers"])
            self._buf = {}
            mods = dict(self.net.named_modules())
            alias = self.spec.get("alias", {})
            for ln in self.layers:
                mods[alias.get(ln, ln)].register_forward_hook(self._hook(ln))
        elif kind == "hf_vit":
            from transformers import AutoConfig, AutoModel

            hf = self.spec["hf_id"]
            self.net = AutoModel.from_config(AutoConfig.from_pretrained(hf)) if untrained else AutoModel.from_pretrained(hf)
            self.layers = list(layers or [f"block{i}" for i in self.spec["hidden"]] + ["pooled"])
        elif kind == "clip":
            from transformers import AutoConfig, CLIPModel

            hf = self.spec["hf_id"]
            self.net = CLIPModel(AutoConfig.from_pretrained(hf)) if untrained else CLIPModel.from_pretrained(hf)
            self.layers = list(layers or [f"block{i}" for i in self.spec["hidden"]] + ["embed"])
            self._tok = None
        self.net.eval()

    def _hook(self, ln):
        def fn(_m, _i, out):
            self._buf[ln] = _pool(out, self.pool)
        return fn

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        kind = self.spec["kind"]
        if kind in ("tv", "tv_ckpt", "tv_url", "openclip", "scratch_ckpt"):
            self._buf = {}
            self.net(x)
            return {ln: self._buf[ln] for ln in self.layers}
        if kind == "hf_vit":
            out = self.net(pixel_values=x, output_hidden_states=True)
            res = self._blocks(out.hidden_states)
            if "pooled" in self.layers:
                res["pooled"] = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
            return res
        # clip
        vo = self.net.vision_model(pixel_values=x, output_hidden_states=True)
        res = self._blocks(vo.hidden_states)
        if "embed" in self.layers:
            res["embed"] = self.net.visual_projection(vo.pooler_output)
        return res

    def _blocks(self, hidden):
        """block<i> = hidden state i (0 = patch embedding, i = output of transformer block i)."""
        return {ln: _pool(hidden[int(ln[5:])], self.pool) for ln in self.layers if ln.startswith("block")}

    # ----- CLIP text side (zero-shot counting, cross-modal number line)
    @property
    def has_text(self) -> bool:
        return self.spec["kind"] == "clip"

    @torch.no_grad()
    def encode_text(self, texts: list[str], device) -> torch.Tensor:
        from transformers import AutoTokenizer

        if self._tok is None:
            self._tok = AutoTokenizer.from_pretrained(self.spec["hf_id"])
        tok = self._tok(texts, padding=True, return_tensors="pt").to(device)
        to = self.net.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
        return self.net.text_projection(to.pooler_output)
