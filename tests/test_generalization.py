import numpy as np
import pandas as pd
import pytest

from numsense.analysis.generalization import _baseline_metrics, _ood_decoder_eval
from numsense.analysis.groupitizing import fit_ridge_decoder, ridge_predict, weber_from_predictions


def test_fit_ridge_decoder_matches_ridge_predict():
    rng = np.random.default_rng(12)
    Xtr = rng.normal(size=(50, 80))
    ytr = 2.0 * Xtr[:, 0] - 0.5 * Xtr[:, 1] + 1.5
    Xte = rng.normal(size=(20, 80))
    dec = fit_ridge_decoder(Xtr, ytr)
    assert np.allclose(dec.predict(Xte), ridge_predict(Xtr, ytr, Xte), atol=1e-10)


def test_weber_from_predictions_and_grouping_advantage():
    rng = np.random.default_rng(42)
    rows = []
    for n in [4, 6, 8, 9, 12, 15, 16]:
        for y in range(12):
            rows.append(dict(
                number=n, yoke=y,
                log_size=rng.normal(0, 0.3), log_spacing=rng.normal(0, 0.3),
            ))
    df = pd.DataFrame(rows)
    y_true = np.log(df["number"].to_numpy(float))
    pred_rand = y_true + rng.normal(0, 0.28, len(df))
    pred_grp = y_true + rng.normal(0, 0.12, len(df))
    w_rand = weber_from_predictions(pred_rand, df)
    w_grp = weber_from_predictions(pred_grp, df)
    assert 0.18 < w_rand["weber_w"] < 0.38
    assert 0.08 < w_grp["weber_w"] < 0.18
    assert np.log(w_rand["weber_w"] / w_grp["weber_w"]) > 0.4


def test_ood_decoder_excludes_ood_from_fitting_and_captures_bias():
    rng = np.random.default_rng(99)
    id_rows, ood_rows = [], []
    for n in [4, 6, 8, 9, 12, 15, 16]:
        for y in range(8):
            id_rows.append(dict(
                split="id_test", number=n, arrangement="random", yoke=y,
                log_size=rng.normal(0, 0.2), log_spacing=rng.normal(0, 0.2),
            ))
    for n in [18, 20, 24, 25, 28, 30]:
        for y in range(8):
            ood_rows.append(dict(
                split="ood_test", number=n, arrangement="random", yoke=y,
                log_size=rng.normal(0, 0.2), log_spacing=rng.normal(0, 0.2),
            ))
    id_df = pd.DataFrame(id_rows)
    ood_df = pd.DataFrame(ood_rows)
    full_df = pd.concat([id_df, ood_df], ignore_index=True)
    id_df = full_df[full_df["split"] == "id_test"].copy()
    ood_df = full_df[full_df["split"] == "ood_test"].copy()

    dim = 40
    ax = np.ones(dim) / np.sqrt(dim)
    n_all = full_df["number"].to_numpy(float)
    code = np.where(n_all <= 16, np.log(n_all), np.log(16.0) + 0.5 * (np.log(n_all) - np.log(16.0)))
    X = code[:, None] * ax * 3.0 + rng.normal(0, 0.05, (len(full_df), dim))

    id_out, ood_out, pred_df = _ood_decoder_eval(
        X, id_df, ood_df, "random",
        np.array([4, 6, 8, 9, 12, 15, 16]),
        np.array([18, 20, 24, 25, 28, 30]),
        folds=4, repeats=2, seed=0, max_ratio=1.5,
    )
    assert id_out["log_r"] > 0.95
    assert ood_out["log_r"] > 0.90
    assert ood_out["mean_signed_err"] < -2.0
    assert ood_out["log_bias"] < -0.1
    assert (pred_df["number"] >= 18).all()


def test_constant_train_baseline():
    tr = np.arange(1, 17, dtype=float)
    ev = np.arange(18, 31, dtype=float)
    bs = {b["baseline"]: b for b in _baseline_metrics(tr, ev)}
    assert bs["baseline_train_mean"]["mean_signed_err"] < -10.0
    assert bs["baseline_train_mean"]["mae"] > 10.0
