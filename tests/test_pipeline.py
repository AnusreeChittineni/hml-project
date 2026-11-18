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
