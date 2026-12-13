"""Unit tests for stage 05 (offline)."""
import numpy as np
import pandas as pd

from pipeline.s05_train_prep import (FEATURES, DROPPED_VARIANCE, DROPPED_CORR,
                                    DROPPED_LEAKAGE, selected_features,
                                    fit_scaler, transform, class_weights)


def _toy_df():
    rng = np.random.default_rng(0)
    n = 20
    df = pd.DataFrame({f: rng.normal(size=n) for f in FEATURES})
    df["split"] = ["DS1"] * 10 + ["DS2"] * 10
    df["record"] = ["101"] * 5 + ["106"] * 5 + ["100"] * 5 + ["103"] * 5
    df["aami"] = ["N"] * 15 + ["V"] * 5
    return df


def test_selected_features_excludes_dropped():
    sel = selected_features()
    assert "zcr" not in sel
    assert "rr_next" not in sel
    for f in DROPPED_CORR:
        assert f not in sel
    assert len(sel) == (len(FEATURES) - len(DROPPED_VARIANCE)
                        - len(DROPPED_CORR) - len(DROPPED_LEAKAGE))


def test_fit_scaler_zero_mean_on_train():
    df = _toy_df()
    train = df[df["split"] == "DS1"]
    cols = selected_features()
    sc = fit_scaler(train, cols)
    Xt = sc.transform(train[cols])
    assert np.allclose(Xt.mean(axis=0), 0, atol=1e-10)


def test_transform_preserves_shape():
    df = _toy_df()
    train = df[df["split"] == "DS1"]
    cols = selected_features()
    sc = fit_scaler(train, cols)
    out = transform(df, sc, cols)
    assert out.shape == df.shape
    assert list(out.columns) == list(df.columns)


def test_class_weights_balanced():
    s = pd.Series(["N"] * 9 + ["V"])
    w = class_weights(s)
    assert set(w) == {"N", "V"}
    assert w["V"] > w["N"]