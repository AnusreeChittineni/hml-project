import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torchvision.models import resnet50

from numsense.analysis.dev_aggregate import aggregate_developmental, one_sample_ci
from numsense.analysis.developmental import decode_factorial_representations, decode_id_total
from numsense.models.extract_dev import DEFAULT_LAYERS, extract_developmental
from numsense.models.train_scratch import (
    build_scratch_resnet50,
    compute_state_dict_hash,
    load_scratch_checkpoint,
    regression_metrics,
    train_regime,
)
from numsense.stimuli.developmental import build_developmental_datasets, verify_split_integrity


def test_scratch_model_random_init_and_unconstrained_head():
    m1 = build_scratch_resnet50(init_seed=0)
    m2 = build_scratch_resnet50(init_seed=0)
    m3 = build_scratch_resnet50(init_seed=1)

    assert m1.fc.out_features == 1
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)
    diffs = [not torch.equal(p1, p3) for p1, p3 in zip(m1.parameters(), m3.parameters())]
    assert any(diffs)

    with torch.no_grad():
        m1.fc.bias.fill_(4.0)
        x = torch.randn(4, 3, 224, 224)
        out = m1(x)
    assert out.shape == (4, 1)
    assert torch.isfinite(out).all()
    assert (torch.exp(out) > 16.0).any()


def test_regression_metrics_no_clamping():
    true_n = np.array([20.0, 25.0, 30.0])
    pred_log = np.log(np.array([21.0, 26.0, 29.0]))
    m = regression_metrics(pred_log, true_n)
    assert m["mae"] == pytest.approx(1.0, abs=1e-6)
    assert m["mean_signed_err"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert m["pearson_r"] > 0.985


def test_split_integrity_catches_leakage():
    good = pd.DataFrame([
        dict(image_path="a.png", split="train_mixed", yoke_uid="t1", seed_tag="s1", number=4, arrangement="random"),
        dict(image_path="b.png", split="val", yoke_uid="v1", seed_tag="s2", number=4, arrangement="random"),
        dict(image_path="c.png", split="id_test", yoke_uid="i1", seed_tag="s3", number=12, arrangement="groups"),
        dict(image_path="d.png", split="ood_test", yoke_uid="o1", seed_tag="s4", number=20, arrangement="grid"),
    ])
    summary = verify_split_integrity(good, [4, 12], [20])
    assert summary["ood_test"]["n_min"] == 20

    leak_num = good.copy()
    leak_num.loc[0, "number"] = 20
    with pytest.raises(AssertionError, match="OOD numbers"):
        verify_split_integrity(leak_num, [4, 12], [20])

    leak_yoke = good.copy()
    leak_yoke.loc[1, "yoke_uid"] = "t1"
    with pytest.raises(AssertionError, match="Yoke overlap"):
        verify_split_integrity(leak_yoke, [4, 12], [20])

    leak_path = good.copy()
    leak_path.loc[2, "image_path"] = "a.png"
    with pytest.raises(AssertionError, match="Duplicate image_path"):
        verify_split_integrity(leak_path, [4, 12], [20])


def test_developmental_decoding_synthetic_signals():
    rng = np.random.default_rng(7)
    rows = []
    for t in (8, 12, 16):
        for g in (2, 4):
            for y in range(10):
                rows.append(dict(
                    number=t, group_size=g, n_groups=t // g, yoke=y,
                    log_size=rng.normal(0, 0.3), log_spacing=rng.normal(0, 0.3),
                ))
    df = pd.DataFrame(rows)
    dim = 64
    ax_tot = rng.normal(size=dim)
    ax_tot /= np.linalg.norm(ax_tot)
    X_tot = np.log(df["number"].to_numpy())[:, None] * ax_tot * 5.0 + rng.normal(0, 0.15, (len(df), dim))
    res_tot = decode_factorial_representations(X_tot, df, folds=5, repeats=3, seed=0)
    assert res_tot["r_total"] > 0.9
    assert res_tot["r_total_partial_ngroups"] > 0.8
    assert res_tot["total_cross_gs_r"] > 0.85
    assert abs(res_tot["r_group_count_partial_total"]) < 0.35

    ax_grp = rng.normal(size=dim)
    ax_grp = ax_grp - (ax_grp @ ax_tot) * ax_tot
    ax_grp /= np.linalg.norm(ax_grp)
    X_both = X_tot + np.log(df["n_groups"].to_numpy())[:, None] * ax_grp * 4.0
    res_both = decode_factorial_representations(X_both, df, folds=5, repeats=3, seed=0)
    assert res_both["r_group_count_partial_total"] > 0.75
    assert res_both["r_total_partial_ngroups"] > 0.75

    res_id = decode_id_total(X_tot, df, folds=5, repeats=2, seed=0)
    assert res_id["id_total_r"] > 0.9
    assert res_id["id_total_r2"] > 0.8


def test_checkpoint_resume_and_cache_invalidation(tmp_path, monkeypatch):
    import numsense.config as cfg_mod
    import numsense.models.extract_dev as ed_mod
    import numsense.models.train_scratch as ts_mod
    import numsense.stimuli.developmental as sd_mod

    monkeypatch.setattr(cfg_mod, "ROOT", tmp_path)
    monkeypatch.setattr(sd_mod, "stimuli_dir", lambda c: tmp_path / "data" / "stimuli" / c["run_name"])
    monkeypatch.setattr(sd_mod, "run_dir", lambda c: tmp_path / "results" / c["run_name"])
    monkeypatch.setattr(ts_mod, "ROOT", tmp_path)
    monkeypatch.setattr(ts_mod, "run_dir", lambda c: tmp_path / "results" / c["run_name"])
    monkeypatch.setattr(ed_mod, "run_dir", lambda c: tmp_path / "results" / c["run_name"])

    cfg = {
        "run_name": "unit_dev/seed0",
        "base_run_name": "unit_dev",
        "seed": 0,
        "image_size": 224,
        "stimuli": {
            "group_sizes": [2],
            "factorial": {"totals": [8, 12], "group_sizes": [2, 4], "per_cell": 2},
            "jitter": {"radius_ref": [3.6, 4.9], "hull_ref": [12000, 16000], "grid_max_aspect": 2.0},
        },
        "developmental": {
            "train_numbers": [8, 12],
            "ood_numbers": [18, 20],
            "regimes": ["mixed"],
            "train_per_count": 4,
            "val_per_cell": 2,
            "eval_per_cell": 2,
            "layers": DEFAULT_LAYERS,
            "pool": 2,
        },
        "train": {
            "epochs": 1,
            "batch_size": 4,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "optimizer": "adamw",
            "scheduler": "cosine",
            "loss": "smooth_l1",
            "smooth_l1_beta": 0.1,
            "augment_flips": False,
            "amp": False,
            "device": "auto",
            "num_workers": 0,
            "checkpoint_epochs": [0, 1],
        },
        "extract": {"batch_size": 4, "device": "auto", "dtype": "float32", "num_workers": 0},
        "analysis": {"suite": "developmental", "primary_layer": "avgpool", "folds": 2, "repeats": 2, "max_ratio": 1.5},
    }

    man = build_developmental_datasets(cfg)
    assert (tmp_path / "results" / "unit_dev" / "seed0" / "manifest.csv").exists()

    s1 = train_regime(cfg, man, "mixed", force=True, resume=False)
    assert s1["epochs"] == 1
    ckpt_dir = ts_mod.model_ckpt_dir(cfg, "mixed")
    assert (ckpt_dir / "epoch_0.pt").exists()
    assert (ckpt_dir / "epoch_1.pt").exists()
    assert (ckpt_dir / "best_val.pt").exists()

    net0, ck0 = load_scratch_checkpoint(ckpt_dir / "epoch_0.pt")
    net1, ck1 = load_scratch_checkpoint(ckpt_dir / "epoch_1.pt")
    assert ck0["epoch"] == 0 and ck1["epoch"] == 1
    assert ck0["pretrained"] is False and ck0["weights_init"] == "random"
    assert compute_state_dict_hash(net0.state_dict()) != compute_state_dict_hash(net1.state_dict())

    cfg["train"]["epochs"] = 2
    cfg["train"]["checkpoint_epochs"] = [0, 1, 2]
    s2 = train_regime(cfg, man, "mixed", force=False, resume=True)
    assert s2["epochs"] == 2
    assert (ckpt_dir / "epoch_2.pt").exists()
    log = pd.read_csv(tmp_path / "results" / "unit_dev" / "seed0" / "training_log_mixed.csv")
    assert list(log["epoch"]) == [0, 1, 2]

    fdir = extract_developmental(cfg, man, force=False, regimes=["mixed"], include_imagenet=False)
    ep1_meta_before = json.loads((fdir / "scratch_mixed__ep1.json").read_text())
    ep1_arr_before = np.load(fdir / "scratch_mixed__ep1.npz")["L::avgpool"]
    ep0_arr = np.load(fdir / "scratch_mixed__ep0.npz")["L::avgpool"]
    assert not np.allclose(ep0_arr, ep1_arr_before)

    ck_mod = torch.load(ckpt_dir / "epoch_1.pt", map_location="cpu", weights_only=False)
    with torch.no_grad():
        ck_mod["model_state_dict"]["fc.weight"] += 1.0
    ck_mod["ckpt_hash"] = compute_state_dict_hash(ck_mod["model_state_dict"])
    torch.save(ck_mod, ckpt_dir / "epoch_1.pt")

    extract_developmental(cfg, man, force=False, regimes=["mixed"], include_imagenet=False)
    ep1_meta_after = json.loads((fdir / "scratch_mixed__ep1.json").read_text())
    assert ep1_meta_after["ckpt_hash"] != ep1_meta_before["ckpt_hash"]
    assert ep1_meta_after["sig"] != ep1_meta_before["sig"]


def test_aggregation_handles_incomplete_and_multi_seed(tmp_path, monkeypatch):
    import numsense.analysis.dev_aggregate as da_mod

    monkeypatch.setattr(da_mod, "ROOT", tmp_path)
    base = tmp_path / "results" / "agg_test"
    cfg = {
        "base_run_name": "agg_test",
        "n_seeds": 4,
        "developmental": {"train_numbers": [1, 2, 16], "ood_numbers": [18, 30]},
    }

    for s in range(2):
        sd = base / f"seed{s}"
        sd.mkdir(parents=True)
        pd.DataFrame([
            dict(seed=s, condition="scratch_mixed", regime="mixed", tag="ep0", epoch=0,
                 is_best_val=False, is_final=False, untrained=True, pretrained=False,
                 layer="avgpool", layer_idx=5, depth=1.0, is_primary=True, id_total_r=0.1,
                 r_group_count_partial_total=0.05, r_group_size_partial_total=0.05),
            dict(seed=s, condition="scratch_mixed", regime="mixed", tag="ep4", epoch=4,
                 is_best_val=False, is_final=True, untrained=False, pretrained=False,
                 layer="avgpool", layer_idx=5, depth=1.0, is_primary=True, id_total_r=0.85,
                 r_group_count_partial_total=0.45, r_group_size_partial_total=0.40),
        ]).to_csv(sd / "dev_representations.csv", index=False)

    H_small = aggregate_developmental(cfg)
    d1 = H_small[H_small["hypothesis"] == "D1_numerosity_learning"].iloc[0]
    assert d1["n"] == 2
    assert np.isnan(d1["p"])
    assert d1["verdict"] == "not testable (needs 3+ seeds)"

    for s in range(2, 4):
        sd = base / f"seed{s}"
        sd.mkdir(parents=True)
        pd.DataFrame([
            dict(seed=s, condition="scratch_mixed", regime="mixed", tag="ep0", epoch=0,
                 is_best_val=False, is_final=False, untrained=True, pretrained=False,
                 layer="avgpool", layer_idx=5, depth=1.0, is_primary=True, id_total_r=0.12 + 0.01 * s,
                 r_group_count_partial_total=0.04, r_group_size_partial_total=0.04),
            dict(seed=s, condition="scratch_mixed", regime="mixed", tag="ep4", epoch=4,
                 is_best_val=False, is_final=True, untrained=False, pretrained=False,
                 layer="avgpool", layer_idx=5, depth=1.0, is_primary=True, id_total_r=0.87 + 0.02 * s,
                 r_group_count_partial_total=0.48, r_group_size_partial_total=0.42),
        ]).to_csv(sd / "dev_representations.csv", index=False)

    H_full = aggregate_developmental(cfg)
    d1_full = H_full[H_full["hypothesis"] == "D1_numerosity_learning"].iloc[0]
    assert d1_full["n"] == 4
    assert d1_full["p"] < 0.001
    assert d1_full["verdict"] == "supported"
    assert (base / "results_tidy.csv").exists()
    assert (base / "summary.md").exists()
    assert one_sample_ci([np.nan, 1.0])["n"] == 1
