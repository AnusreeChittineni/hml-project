import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from numsense.analysis.aggregate import (
    _models_md,
    aggregate,
    model_figures,
    publish_model_comparison,
)
from numsense.models.extract import extract_all
from numsense.models.registry import (
    IMAGENET,
    SPECS,
    Encoder,
    load_validated_scratch_model,
    model_key,
    resolve_scratch_ckpt,
)
from numsense.models.train_scratch import build_scratch_resnet50, compute_state_dict_hash
from numsense.stimuli.build import verify_eval_disjoint_from_train


def _make_fake_ckpt(path: Path, seed: int = 0, regime: str = "mixed", epoch: int = 30,
                    arch: str = "resnet50", pretrained: bool = False, weights_init: str = "random",
                    bias_shift: float = 0.0, tamper_hash: bool = False) -> str:
    net = build_scratch_resnet50(init_seed=seed)
    with torch.no_grad():
        net.fc.bias.add_(bias_shift)
    sd = {k: v.cpu() for k, v in net.state_dict().items()}
    h = compute_state_dict_hash(sd)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            model_state_dict=sd,
            ckpt_hash="0000000000000000" if tamper_hash else h,
            arch=arch,
            weights_init=weights_init,
            pretrained=pretrained,
            regime=regime,
            seed=seed,
            init_seed=seed,
            epoch=epoch,
            total_epochs=epoch,
            norm_mean=list(IMAGENET[0]),
            norm_std=list(IMAGENET[1]),
        ),
        path,
    )
    return h


def test_checkpoint_mapping_and_loading(tmp_path, monkeypatch):
    import numsense.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "ROOT", tmp_path)
    p_mix = resolve_scratch_ckpt({"name": "resnet50_num_mixed"}, seed=3)
    p_rnd = resolve_scratch_ckpt({"name": "resnet50_num_random"}, seed=7)
    assert p_mix == tmp_path / "data" / "models" / "developmental" / "seed3" / "mixed" / "epoch_30.pt"
    assert p_rnd == tmp_path / "data" / "models" / "developmental" / "seed7" / "random_only" / "epoch_30.pt"

    expected_hash = _make_fake_ckpt(p_mix, seed=3, regime="mixed", epoch=30, bias_shift=0.25)
    enc = Encoder("resnet50_num_mixed", seed=3, ckpt=str(p_mix),
                  layers=["conv1", "layer1", "layer2", "layer3", "layer4", "avgpool"], pool=2)
    assert enc.ckpt_hash == expected_hash
    assert enc.net.fc.out_features == 1
    assert not enc.net.training
    out = enc(torch.randn(2, 3, 224, 224))
    assert list(out.keys()) == ["conv1", "layer1", "layer2", "layer3", "layer4", "avgpool"]
    assert out["avgpool"].shape == (2, 2048)
    assert out["conv1"].shape == (2, 64 * 4)


def test_missing_or_incompatible_checkpoints_fail_clearly(tmp_path, monkeypatch):
    import numsense.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "ROOT", tmp_path)
    missing_p = tmp_path / "data" / "models" / "developmental" / "seed0" / "mixed" / "epoch_30.pt"
    with pytest.raises(FileNotFoundError, match="Missing developmental checkpoint"):
        load_validated_scratch_model(missing_p, "mixed", 30, 0)

    with pytest.raises(ValueError, match="requires a trained checkpoint"):
        Encoder("resnet50_num_mixed", untrained=True, seed=0)

    bad_regime = tmp_path / "bad_regime.pt"
    _make_fake_ckpt(bad_regime, seed=0, regime="random_only", epoch=30)
    with pytest.raises(ValueError, match="regime mismatch"):
        load_validated_scratch_model(bad_regime, "mixed", 30, 0)

    bad_epoch = tmp_path / "bad_epoch.pt"
    _make_fake_ckpt(bad_epoch, seed=0, regime="mixed", epoch=10)
    with pytest.raises(ValueError, match="epoch mismatch"):
        load_validated_scratch_model(bad_epoch, "mixed", 30, 0)

    bad_seed = tmp_path / "bad_seed.pt"
    _make_fake_ckpt(bad_seed, seed=1, regime="mixed", epoch=30)
    with pytest.raises(ValueError, match="seed mismatch"):
        load_validated_scratch_model(bad_seed, "mixed", 30, 0)

    bad_pre = tmp_path / "bad_pre.pt"
    _make_fake_ckpt(bad_pre, seed=0, regime="mixed", epoch=30, pretrained=True)
    with pytest.raises(ValueError, match="from-scratch initialization"):
        load_validated_scratch_model(bad_pre, "mixed", 30, 0)

    bad_arch = tmp_path / "bad_arch.pt"
    _make_fake_ckpt(bad_arch, seed=0, regime="mixed", epoch=30, arch="resnet18")
    with pytest.raises(ValueError, match="Incompatible architecture"):
        load_validated_scratch_model(bad_arch, "mixed", 30, 0)

    bad_hash = tmp_path / "bad_hash.pt"
    _make_fake_ckpt(bad_hash, seed=0, regime="mixed", epoch=30, tamper_hash=True)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_validated_scratch_model(bad_hash, "mixed", 30, 0)


def test_feature_cache_invalidates_on_checkpoint_change(tmp_path, monkeypatch):
    import numsense.config as cfg_mod
    import numsense.models.extract as ex_mod

    monkeypatch.setattr(cfg_mod, "ROOT", tmp_path)
    monkeypatch.setattr(ex_mod, "run_dir", lambda c: tmp_path / "results" / c["run_name"])

    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True)
    paths = []
    for i in range(4):
        p = img_dir / f"im_{i}.png"
        Image.new("RGB", (64, 64), (255, 255, 255)).save(p)
        paths.append(str(p))
    man = pd.DataFrame(dict(image_path=paths, format=["set"] * 4, number=[4, 6, 8, 9]))

    ckpt_p = tmp_path / "data" / "models" / "developmental" / "seed0" / "mixed" / "epoch_30.pt"
    h1 = _make_fake_ckpt(ckpt_p, seed=0, regime="mixed", epoch=30, bias_shift=0.0)

    cfg = {
        "run_name": "cache_test/seed0",
        "seed": 0,
        "image_size": 224,
        "stimuli": {"per_cell": 1},
        "models": [{"name": "resnet50_num_mixed", "layers": ["conv1", "avgpool"], "pool": 2}],
        "extract": {"batch_size": 4, "device": "cpu", "dtype": "float32", "num_workers": 0},
    }

    extract_all(cfg, man, force=False)
    meta1 = json.loads((tmp_path / "results" / "cache_test" / "seed0" / "features" / "resnet50_num_mixed.json").read_text())
    assert meta1["ckpt_hash"] == h1

    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    with torch.no_grad():
        ck["model_state_dict"]["conv1.weight"].add_(0.5)
    h2 = compute_state_dict_hash(ck["model_state_dict"])
    ck["ckpt_hash"] = h2
    torch.save(ck, ckpt_p)

    extract_all(cfg, man, force=False)
    meta2 = json.loads((tmp_path / "results" / "cache_test" / "seed0" / "features" / "resnet50_num_mixed.json").read_text())
    assert meta2["ckpt_hash"] == h2
    assert meta2["sig"] != meta1["sig"]


def test_eval_configs_match_team_protocol_and_train_separation(tmp_path, monkeypatch):
    import numsense.config as cfg_mod

    root = Path(__file__).resolve().parents[1]
    base_cfg = yaml.safe_load((root / "configs" / "models.yaml").read_text(encoding="utf-8"))
    num_cfg = yaml.safe_load((root / "configs" / "models_numerosity.yaml").read_text(encoding="utf-8"))
    comb_cfg = yaml.safe_load((root / "configs" / "models_combined.yaml").read_text(encoding="utf-8"))

    for key in ("n_seeds", "image_size", "numbers", "stimuli"):
        assert num_cfg[key] == base_cfg[key]
        assert comb_cfg[key] == base_cfg[key]
    for akey in ("primary_layer", "folds", "repeats", "max_ratio"):
        assert num_cfg["analysis"][akey] == base_cfg["analysis"][akey]
        assert comb_cfg["analysis"][akey] == base_cfg["analysis"][akey]

    num_keys = [model_key(m) for m in num_cfg["models"]]
    assert num_keys == ["resnet50_num_mixed", "resnet50_num_random"]
    for m in num_cfg["models"]:
        assert m["layers"] == ["conv1", "layer1", "layer2", "layer3", "layer4", "avgpool"]
        assert m["pool"] == 2
        assert m["group"] == "ResNet-50, training"

    comb_keys = [model_key(m) for m in comb_cfg["models"]]
    for orig_m in base_cfg["models"]:
        assert model_key(orig_m) in comb_keys
    assert "resnet50_num_mixed" in comb_keys
    assert "resnet50_num_random" in comb_keys

    monkeypatch.setattr(cfg_mod, "ROOT", tmp_path)
    dev_dir = tmp_path / "data" / "stimuli" / "developmental" / "seed0"
    dev_dir.mkdir(parents=True)
    pd.DataFrame([
        dict(image_path="data/stimuli/developmental/seed0/train_mixed/a.png", split="train_mixed"),
    ]).to_csv(dev_dir / "manifest.csv", index=False)

    good_eval = pd.DataFrame([dict(image_path="data/stimuli/models/seed0/set/dots_random/n04_0000.png")])
    verify_eval_disjoint_from_train(good_eval, {"seed": 0})

    bad_eval = pd.DataFrame([dict(image_path="data/stimuli/developmental/seed0/train_mixed/a.png")])
    with pytest.raises(AssertionError, match="developmental"):
        verify_eval_disjoint_from_train(bad_eval, {"seed": 0})


def test_combined_aggregation_missing_clipart_and_no_depth_truncation(tmp_path, monkeypatch):
    import numsense.analysis.aggregate as agg_mod

    monkeypatch.setattr(agg_mod, "ROOT", tmp_path)
    layers = ["conv1", "layer1", "layer2", "layer3", "layer4", "avgpool"]
    models_spec = [
        {"name": "resnet50", "label": "ResNet-50 (ImageNet labels)", "group": "ResNet-50, training", "layers": layers},
        {"name": "resnet50", "untrained": True, "label": "ResNet-50 untrained", "layers": layers},
        {"name": "dino_resnet50", "label": "ResNet-50 DINO", "group": "ResNet-50, training", "baseline": "resnet50__untrained", "layers": layers},
        {"name": "clip_resnet50", "label": "ResNet-50 CLIP", "group": "ResNet-50, training", "baseline": "resnet50__untrained", "layers": layers},
        {"name": "sin_resnet50", "label": "ResNet-50 SIN", "group": "ResNet-50, training", "baseline": "resnet50__untrained", "layers": layers},
        {"name": "resnet50_num_mixed", "label": "ResNet-50 Numerosity (mixed)", "group": "ResNet-50, training", "baseline": "resnet50__untrained", "layers": layers},
        {"name": "resnet50_num_random", "label": "ResNet-50 Numerosity (random-only)", "group": "ResNet-50, training", "baseline": "resnet50__untrained", "layers": layers},
    ]
    rng = np.random.default_rng(1)
    orig_models = ["resnet50", "resnet50__untrained", "dino_resnet50", "clip_resnet50", "sin_resnet50"]
    new_models = ["resnet50_num_mixed", "resnet50_num_random"]
    gains = {
        "resnet50": 0.14,
        "resnet50__untrained": -0.25,
        "dino_resnet50": -0.15,
        "clip_resnet50": 0.04,
        "sin_resnet50": -0.15,
        "resnet50_num_mixed": 0.08,
        "resnet50_num_random": -0.12,
    }

    for run_name, subset, items in (("models", orig_models, ("dots", "clipart")), ("models_numerosity", new_models, ("dots",))):
        for s in range(4):
            sd = tmp_path / "results" / run_name / f"seed{s}"
            sd.mkdir(parents=True)
            w_rows, gc_rows = [], []
            for mk in subset:
                for li, ln in enumerate(layers):
                    for it in items:
                        g_eff = gains[mk] * (li / 5.0)
                        for arr, mult in (("random", 1.0), ("groups", np.exp(-g_eff)), ("grid", np.exp(-g_eff))):
                            w = 0.14 * mult * np.exp(rng.normal(0, 0.01))
                            w_rows.append(dict(
                                seed=s, model=mk, untrained=(mk == "resnet50__untrained"),
                                layer=ln, layer_idx=li, item=it, arrangement=arr,
                                weber_w=w, weber_w_raw=w, choice_acc=0.85, decode_r=0.9,
                                b_size=0.0, b_spacing=0.0, at_bound=False,
                            ))
                    gc_rows.append(dict(
                        seed=s, model=mk, untrained=(mk == "resnet50__untrained"),
                        layer=ln, layer_idx=li, item="dots",
                        r_group_count=0.2 + 0.1 * li, r_total=0.8,
                    ))
            pd.DataFrame(w_rows).to_csv(sd / "core_weber.csv", index=False)
            pd.DataFrame(gc_rows).to_csv(sd / "core_groupcount.csv", index=False)

    ph_dir = tmp_path / "results" / "models_photos"
    ph_dir.mkdir(parents=True)
    pd.DataFrame([
        dict(model=mk, layer="avgpool", advantage=-0.4, p_greater=0.9, p_less=0.1,
             null_lo=-0.5, null_hi=0.5, permutations=100, n_per_layout=50)
        for mk in orig_models
    ]).to_csv(ph_dir / "core_photo_test.csv", index=False)

    cfg = {
        "base_run_name": "models_numerosity/combined",
        "n_seeds": 4,
        "merge_runs": ["models", "models_numerosity"],
        "models": models_spec,
        "analysis": {
            "primary_model": "resnet50",
            "primary_layer": "avgpool",
            "photos_run": "models_photos",
            "human_reference": {"source": "ref", "w_random": 0.118, "w_groups": 0.099},
        },
    }

    H = aggregate(cfg)
    assert (H["hypothesis"] == "H1").any()
    out_dir = tmp_path / "results" / "models_numerosity" / "combined"
    M = pd.read_csv(out_dir / "models.csv").set_index("model")
    assert set(M.index) == set(orig_models + new_models)
    assert np.isnan(M.loc["resnet50_num_mixed", "clipart_estimate"])
    assert np.isnan(M.loc["resnet50_num_mixed", "photo_estimate"])
    assert np.isfinite(M.loc["resnet50_num_mixed", "dots_p_holm"])
    assert np.isfinite(M.loc["resnet50_num_mixed", "vs_untrained_estimate"])
    md_text = "\n".join(_models_md(M.reset_index(), cfg))
    assert "not evaluated" in md_text

    assert (out_dir / "figures" / "model_comparison.png").exists()
    assert (out_dir / "figures" / "advantage_by_depth_models.png").exists()

    with pytest.raises(ValueError, match="partial results"):
        publish_model_comparison(out_dir, docs_dir=tmp_path / "docs", min_seeds=10, force=False)

    pub_dir = publish_model_comparison(out_dir, docs_dir=tmp_path / "docs", min_seeds=4, force=False)
    assert (pub_dir / "models.csv").exists()
    assert (tmp_path / "docs" / "figures" / "model_comparison.png").exists()
    assert (tmp_path / "docs" / "figures" / "advantage_by_depth_models.png").exists()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    orig_savefig = plt.Figure.savefig
    captured_lines = []

    def spy_savefig(self, fname, *args, **kwargs):
        if str(fname).endswith("advantage_by_depth_models.png"):
            for ax in self.axes:
                captured_lines.append(len(ax.lines))
        return orig_savefig(self, fname, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", spy_savefig)
    adv = pd.read_csv(out_dir / "advantage.csv")
    model_figures(out_dir, cfg, agg_mod.model_info(cfg), adv, M.reset_index(), "resnet50")
    assert captured_lines and captured_lines[0] >= 7
