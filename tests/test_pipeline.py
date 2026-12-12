import random

import numpy as np
import pytest
from scipy import ndimage

from numsense.analysis.core import cosine, number_line, similarity_effects
from numsense.analysis.crossformat import cross_unit
from numsense.analysis.probes import probe_unit
from numsense.stimuli.scenes import render_scene
from numsense.stimuli.sets import render_set


@pytest.mark.parametrize("cond", ["dots_area", "dots_perim", "shapes_mixed", "shapes_random", "clipart"])
@pytest.mark.parametrize("n", [1, 4, 9, 16])
def test_set_has_n_separate_items(cond, n):
    img, meta = render_set(cond, n, random.Random(n), 224)
    a = np.asarray(img).astype(int)
    bg = a[0, 0]
    fg = np.abs(a - bg).sum(-1) > 30
    if cond != "clipart":  # icons have internal parts; their count is checked via placement
        _, k = ndimage.label(fg, structure=np.ones((3, 3)))  # 8-connected: star tips are thin
        assert k == n
    assert meta["total_area"] > 0


@pytest.mark.parametrize("arr,n,g", [("groups", 12, 3), ("groups", 24, 2), ("groups", 30, 6), ("grid", 12, None),
                                     ("grid", 25, None), ("random", 30, None)])
def test_arrangements_exact_and_area_matched(arr, n, g):
    img, meta = render_set("dots_area", n, random.Random(n), arrangement=arr, group_size=g)
    a = np.asarray(img).astype(int)
    _, k = ndimage.label(np.abs(a - 255).sum(-1) > 30, structure=np.ones((3, 3)))
    assert k == n  # every dot separable
    _, ref = render_set("dots_area", n, random.Random(0), arrangement="random")
    assert abs(meta["total_area"] / ref["total_area"] - 1) < 0.1  # item size matched across arrangements
    if arr == "groups":
        assert meta["n_groups"] == n // g


def test_groups_are_visibly_grouped():
    """Nearest-neighbour spacing inside groups is much smaller than for a random scatter."""
    _, grp = render_set("dots_area", 24, random.Random(1), arrangement="groups", group_size=4)
    _, rnd = render_set("dots_area", 24, random.Random(1), arrangement="random")
    assert grp["nn_dist"] < 0.8 * rnd["nn_dist"]


def test_unit_tuning_separates_total_and_group_size():
    from numsense.analysis.grouping import unit_tuning
    import pandas as pd

    rng = np.random.default_rng(0)
    rows, X = [], []
    for t in (12, 18, 24):
        for g in (2, 3, 6):
            for _ in range(12):
                v = rng.normal(0, 1, 60)
                v[:20] += np.log(t) * 3      # 20 total-tuned units
                v[20:30] += g * 0.8          # 10 group-size-tuned units
                X.append(v)
                rows.append(dict(number=t, group_size=g))
    r = unit_tuning(np.array(X), pd.DataFrame(rows))
    assert 0.25 < r["frac_total"] < 0.45 and 0.1 < r["frac_group_size"] < 0.25
    assert r["decode_total_acc"] > 0.9 and r["total_transfer_across_group_size"] > 0.6  # chance = 1/3


def test_weber_fit_recovers_w():
    from numsense.analysis.grouping import _phi, fit_weber

    n1 = np.array([10, 12, 15, 20, 8, 16])
    n2 = np.array([11, 14, 18, 25, 10, 20])
    acc = _phi(np.abs(n1 - n2) / (0.2 * np.sqrt(n1 ** 2 + n2 ** 2)))
    assert abs(fit_weber(n1, n2, acc) - 0.2) < 0.01


def test_dots_area_is_controlled():
    areas = [render_set("dots_area", n, random.Random(0))[1]["total_area"] for n in (1, 5, 9)]
    assert max(areas) / min(areas) < 1.25


def test_scene_variants_share_layout():
    v = render_scene("incongruent", 5, 8, random.Random(1))
    assert set(v) == {"full", "no_symbol", "no_set"}
    full, nosym = np.asarray(v["full"][0]), np.asarray(v["no_symbol"][0])
    assert (full != nosym).any()  # poster removed
    assert v["full"][1]["set_number"] == 5 and v["full"][1]["symbol_number"] == 8


def _toy_log_code(ns, reps=20, noise=0.3, seed=0, dim=128, offset=0.0, nuisance=3.0, n_nuis=20):
    """Embeddings that encode log(n) along one shared axis, plus many strong nuisance axes
    (like real activations, where number is one of many sources of variance) and noise."""
    rng = np.random.default_rng(seed)
    axis = np.ones(dim) / np.sqrt(dim)
    nuis = np.linalg.qr(rng.normal(size=(dim, n_nuis)))[0].T  # unit-specific nuisance directions
    X, y = [], []
    for n in ns:
        for _ in range(reps):
            X.append(np.log(n) * axis * 3 + offset + rng.normal(0, nuisance, n_nuis) @ nuis
                     + rng.normal(0, noise, dim) + 5)
            y.append(n)
    return np.array(X), np.array(y)


def test_effects_detect_log_code():
    ns = np.arange(1, 10)
    X, y = _toy_log_code(ns)
    M = np.stack([X[y == n].mean(0) for n in ns])
    M = M - M.mean(0)
    S = cosine(M + np.random.default_rng(1).normal(0, 0.05, M.shape))
    e = similarity_effects(S, ns)
    assert e["distance_rho"] < -0.5
    assert number_line(S, ns)["mnl_rho"] > 0.9


def test_cross_format_shared_vs_unrelated():
    ns = np.arange(1, 10)
    Xa, ya = _toy_log_code(ns, seed=0)
    Xb, yb = _toy_log_code(ns, seed=1, offset=2.0)      # same axis, different offset: shared code
    shared = cross_unit(Xa, ya, Xb, yb)
    rng = np.random.default_rng(2)
    Xc = rng.normal(size=Xb.shape)                        # no number information
    unrelated = cross_unit(Xa, ya, Xc, yb)
    assert shared["rsa_p"] < 0.05 and shared["decode_p"] < 0.05 and shared["diag_advantage_p"] < 0.05
    assert unrelated["rsa_p"] > 0.05 and unrelated["decode_a2b_p"] > 0.05 and unrelated["diag_advantage_p"] > 0.05


def test_probe_metrics():
    X, y = _toy_log_code(np.arange(1, 10), reps=30, noise=0.02)
    r = probe_unit(X, y, folds=3)
    assert r["probe_r2"] > 0.9 and r["exact_acc"] > 0.5


# ---------------------------------------------------------------- core experiment (matched stimuli, w, photos)
JIT = dict(radius_ref=[3.6, 4.9], hull_ref=[12000, 16000])


@pytest.mark.parametrize("arr,n,g", [("random", 30, None), ("groups", 30, 2), ("groups", 10, 5), ("groups", 4, 2),
                                     ("grid", 12, None), ("grid", 28, None), ("grid", 18, None)])
def test_matched_layouts_share_area_and_hull_and_keep_items_apart(arr, n, g):
    from numsense.stimuli.matched import draw_yokes, layout_hull, place_matched

    for y in draw_yokes(n, 3, 0, JIT):
        placed, meta = place_matched(n, y["radius"], y["hull"], arr, random.Random(y["yoke"]), group_size=g)
        assert abs(layout_hull(placed) / y["hull"] - 1) <= 0.05
        img, cues = render_set("dots", n, random.Random(0), layout=(placed, meta))
        _, k = ndimage.label(np.asarray(img).astype(int).sum(-1) < 735, structure=np.ones((3, 3)))
        assert k == n and abs(cues["item_radius"] - y["radius"]) < 1e-9


def test_jittered_cues_are_independent_of_number():
    from numsense.stimuli.matched import draw_yokes

    v = [(np.log(n), np.log(n * y["radius"] ** 4), np.log(y["hull"] ** 2 / n))
         for n in range(4, 31) for y in draw_yokes(n, 16, 0, JIT)]
    c = np.corrcoef(np.array(v).T)
    assert abs(c[0, 1]) < 0.05 and abs(c[0, 2]) < 0.05
    assert np.array(v)[:, 1].std() > 0.2 and np.array(v)[:, 2].std() > 0.1  # and they do vary


def _decoder_toy(noise, cue=0.0, seed=0, dim=300, k=16):
    """Features carry log n (+ cue * log size) on one axis, with scalar noise on that axis."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    n = np.repeat([4, 6, 8, 9, 12, 15, 16, 18, 20, 24, 25, 28, 30], k)
    size, spacing = rng.normal(0, 0.4, len(n)), rng.normal(0, 0.3, len(n))
    ax = rng.normal(size=dim)
    code = np.log(n) + cue * size + rng.normal(0, noise, len(n))
    X = code[:, None] * ax + rng.normal(0, 0.01, (len(n), dim))
    return X, pd.DataFrame(dict(number=n, yoke=np.tile(np.arange(k), 13), log_size=size, log_spacing=spacing))


def test_decode_weber_recovers_noise_and_removes_cue():
    from numsense.analysis.groupitizing import decode_weber

    # SD of log-number noise = Weber fraction, because d ~ (log n_b - log n_a) / sqrt(2)
    lo, hi = (decode_weber(*_decoder_toy(s), repeats=3)["weber_w"] for s in (0.1, 0.2))
    assert 0.07 < lo < 0.13 and 0.16 < hi < 0.26
    r = decode_weber(*_decoder_toy(0.1, cue=0.5), repeats=3)
    assert r["weber_w_raw"] > 1.4 * r["weber_w"] and r["b_size"] > 1  # cue noise is attributed to size


def test_decode_weber_is_at_chance_without_signal():
    from numsense.analysis.groupitizing import decode_weber

    X, df = _decoder_toy(0.1)
    r = decode_weber(np.random.default_rng(1).normal(size=X.shape), df, repeats=3)
    assert 0.4 < r["choice_acc"] < 0.6 and r["weber_w"] > 1


def test_ridge_predict_matches_sklearn():
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from numsense.analysis.groupitizing import ALPHAS, ridge_predict

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 150))
    y = X[:, 0] + rng.normal(0, 0.5, 60) + 3
    ref = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS * 150)).fit(X[:45], y[:45]).predict(X[45:])
    assert np.allclose(ridge_predict(X[:45], y[:45], X[45:]), ref, atol=1e-3)


def test_group_count_and_total_are_scored_apart():
    import pandas as pd

    from numsense.analysis.groupitizing import decode_group_count

    rng = np.random.default_rng(0)
    df = pd.DataFrame([dict(number=n, group_size=g, n_groups=n // g, yoke=i, log_size=rng.normal(), log_spacing=rng.normal())
                       for n in (12, 18, 24) for g in (2, 3, 6) for i in range(12)])
    ax = rng.normal(size=80)
    X = np.log(df["number"].to_numpy())[:, None] * ax * 4 + rng.normal(0, 0.2, (len(df), 80))
    r = decode_group_count(X, df, repeats=2)
    assert r["r_total"] > 0.8 and abs(r["r_group_count"]) < 0.3


def test_gap_score_separates_clusters_from_scatter():
    from numsense.datasets.layout import gap_score

    s, k = gap_score([[0, 0], [1, 0], [0, 1], [10, 10], [11, 10], [10, 11]])
    assert s > 5 and k == 2
    assert gap_score([[0, 0], [1, 0], [2, 0], [3, 0], [10, 0]])[0] == 1.0  # a lone item is not a group
    assert gap_score([[0, 0], [1, 0], [2, 0], [3, 0]])[0] == 1.0


def test_holm():
    from numsense.analysis.aggregate import holm

    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_token_pooling_keeps_cls_and_patch_grid():
    import torch

    from numsense.models.registry import _pool

    t = torch.randn(2, 1 + 16, 8)  # CLS + 4x4 patches
    assert torch.equal(_pool(t, 1), t[:, 0])  # pool 1: CLS only, as before
    out = _pool(t, 2)
    assert out.shape == (2, 8 + 4 * 8)
    assert torch.equal(out[:, :8], t[:, 0])
    top_left = t[:, 1:].reshape(2, 4, 4, 8)[:, :2, :2].mean(dim=(1, 2))  # channel-major grid, cell (0, 0)
    assert torch.allclose(out[:, 8::4], top_left, atol=1e-6)


def test_primary_layer_falls_back_to_last():
    from numsense.analysis.groupitizing import primary_layer

    cfg = {"analysis": {"primary_layer": "avgpool"}}
    assert primary_layer(cfg, ["conv1", "layer4", "avgpool"]) == "avgpool"
    assert primary_layer(cfg, ["features.1", "classifier.5"]) == "classifier.5"
    assert primary_layer(cfg, ["a", "b", "c"], {"primary_layer": "b"}) == "b"


def test_model_comparison_table(tmp_path):
    import pandas as pd

    from numsense.analysis.aggregate import _annotate, _read, advantages, compare_models, model_info

    cfg = {"analysis": {"primary_layer": "avgpool"},
           "models": [{"name": "a", "group": "g"}, {"name": "a", "untrained": True}, {"name": "b", "group": "g", "baseline": "a__untrained"}]}
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(5):
        for model, gain in (("a", 0.2), ("a__untrained", 0.0), ("b", -0.1)):
            for li, ln in enumerate(["conv1", "layer4", "avgpool"]):
                for arr, w in (("random", 0.12), ("groups", 0.12 * np.exp(-gain * li / 2)), ("grid", 0.12)):
                    rows.append(dict(seed=seed, model=model, untrained=model.endswith("untrained"), layer=ln, layer_idx=li,
                                     item="dots", arrangement=arr, weber_w=w * np.exp(rng.normal(0, 0.01))))
    d = tmp_path / "seed0"
    d.mkdir()
    df = pd.DataFrame(rows)
    df[df["model"] != "b"].to_csv(d / "core_weber.csv", index=False)
    df[df["model"] == "b"].to_csv(d / "core_weber__b.csv", index=False)  # a parallel per-model run
    w = _annotate(_read([d], "core_weber"), cfg)
    assert len(w) == len(df) and w.loc[w["layer"] == "avgpool", "is_primary"].all()
    adv = advantages(w)
    M = compare_models(cfg, model_info(cfg), adv, pd.DataFrame(columns=["model", "item"]), pd.DataFrame(), "a").set_index("model")
    assert M.loc["a", "dots_estimate"] == pytest.approx(0.2, abs=0.03) and M.loc["a", "dots_p_holm"] < 0.05
    assert M.loc["b", "dots_estimate"] < 0 and M.loc["b", "dots_p_holm"] > 0.5
    assert M.loc["b", "vs_untrained_estimate"] == pytest.approx(-0.1, abs=0.03)  # b is compared with a__untrained
    assert np.isnan(M.loc["a__untrained"].get("dots_p_holm", np.nan))  # untrained rows are not tested
