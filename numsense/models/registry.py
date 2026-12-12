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
                 layers: list[str] | None = None, pool: int = 1):
        super().__init__()
        if name not in SPECS:
            raise KeyError(f"unknown model {name}; available: {sorted(SPECS)}")
        self.name, self.untrained, self.spec = name, untrained, SPECS[name]
        self.family = self.spec["family"]
        self.pool = int(pool)
        self.mean, self.std = self.spec["norm"]
        torch.manual_seed(seed)
        kind = self.spec["kind"]
        if kind in ("tv", "tv_ckpt", "tv_url", "openclip"):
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
        if kind in ("tv", "tv_ckpt", "tv_url", "openclip"):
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
