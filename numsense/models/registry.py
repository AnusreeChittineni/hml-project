"""Model zoo: CNNs, ViTs (supervised + self-supervised) and a multimodal (CLIP) encoder.

Every model maps a batch of 224x224 images to {layer_name: (B, D) array}:
  conv feature maps -> global average pool;  transformer tokens -> CLS token;  vectors as-is.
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


def _pool(t: torch.Tensor) -> torch.Tensor:
    if isinstance(t, (tuple, list)):
        t = t[0]
    if t.dim() == 4:
        return t.mean(dim=(2, 3))
    if t.dim() == 3:
        return t[:, 0].clone()
    return t.flatten(1).clone()  # clone: later in-place ReLUs would otherwise overwrite it


class Encoder(nn.Module):
    """Uniform wrapper: forward(x) -> dict layer -> (B, D) tensor."""

    def __init__(self, name: str, untrained: bool = False, seed: int = 0, ckpt: str | None = None):
        super().__init__()
        if name not in SPECS:
            raise KeyError(f"unknown model {name}; available: {sorted(SPECS)}")
        self.name, self.untrained, self.spec = name, untrained, SPECS[name]
        self.family = self.spec["family"]
        self.mean, self.std = self.spec["norm"]
        torch.manual_seed(seed)
        kind = self.spec["kind"]
        if kind in ("tv", "tv_ckpt"):
            import torchvision.models as tvm

            if kind == "tv":
                self.net = getattr(tvm, name)(weights=None if untrained else "DEFAULT")
            else:
                from ..config import resolve

                ck = torch.load(resolve(ckpt or self.spec["ckpt"]), map_location="cpu")
                self.net = getattr(tvm, self.spec["base"])(weights=None)
                self.net.fc = nn.Linear(self.net.fc.in_features, ck["n_classes"])
                if not untrained:
                    self.net.load_state_dict(ck["state_dict"])
            self.layers = list(self.spec["layers"])
            self._buf = {}
            mods = dict(self.net.named_modules())
            for ln in self.layers:
                mods[ln].register_forward_hook(self._hook(ln))
        elif kind == "hf_vit":
            from transformers import AutoConfig, AutoModel

            hf = self.spec["hf_id"]
            self.net = AutoModel.from_config(AutoConfig.from_pretrained(hf)) if untrained else AutoModel.from_pretrained(hf)
            self.layers = [f"block{i}" for i in self.spec["hidden"]] + ["pooled"]
        elif kind == "clip":
            from transformers import AutoConfig, CLIPModel

            hf = self.spec["hf_id"]
            self.net = CLIPModel(AutoConfig.from_pretrained(hf)) if untrained else CLIPModel.from_pretrained(hf)
            self.layers = [f"block{i}" for i in self.spec["hidden"]] + ["embed"]
            self._tok = None
        self.net.eval()

    def _hook(self, ln):
        def fn(_m, _i, out):
            self._buf[ln] = _pool(out)
        return fn

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        kind = self.spec["kind"]
        if kind in ("tv", "tv_ckpt"):
            self._buf = {}
            self.net(x)
            return {ln: self._buf[ln] for ln in self.layers}
        if kind == "hf_vit":
            out = self.net(pixel_values=x, output_hidden_states=True)
            res = {f"block{i}": out.hidden_states[i][:, 0] for i in self.spec["hidden"]}
            res["pooled"] = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
            return res
        # clip
        vo = self.net.vision_model(pixel_values=x, output_hidden_states=True)
        res = {f"block{i}": vo.hidden_states[i][:, 0] for i in self.spec["hidden"]}
        res["embed"] = self.net.visual_projection(vo.pooler_output)
        return res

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
