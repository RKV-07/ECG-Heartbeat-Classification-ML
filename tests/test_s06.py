"""Unit tests for stage 06 pure functions (offline)."""
import numpy as np
import pandas as pd
import pytest

from pipeline.s06_cv_train import (make_cv_splits, metric_dict, build_estimator,
                                   param_grid, oversample_minority)


def test_make_cv_splits_groups_disjoint():
    groups = np.array(["a"] * 6 + ["b"] * 6 + ["c"] * 6 + ["d"] * 6)
    y = np.array([0] * 12 + [1] * 12)
    splits = make_cv_splits(groups, y, n_splits=3)
    assert len(splits) == 3
    for tr, te in splits:
        assert set(groups[tr]).isdisjoint(set(groups[te]))


def test_metric_dict_keys():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    m = metric_dict(y, p)
    assert set(m) == {"balanced_accuracy", "macro_f1"}
    assert 0 <= m["balanced_accuracy"] <= 1


def test_build_estimator_and_grid():
    for name in ["lgbm", "xgb", "rf"]:
        est = build_estimator(name)
        assert hasattr(est, "fit")
        g = param_grid(name)
        assert isinstance(g, dict) and len(g) > 0


def test_build_estimator_unknown():
    with pytest.raises(ValueError):
        build_estimator("svm")


def test_oversample_minority_f_only():
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({
        "rr_prev": rng.normal(size=n),
        "qrs_width": rng.normal(size=n),
        "aami": ["N"] * 40 + ["V"] * 12 + ["F"] * 8,
        "record": ["101"] * n,
        "sample_det": np.arange(n),
        "ann_sample": np.arange(n),
        "symbol": ["N"] * n,
        "split": ["DS1"] * n,
    })
    out = oversample_minority(df, target=30, seed=42)
    counts = out["aami"].value_counts()
    assert counts["V"] == 12  # untouched: only F is in `only`
    assert counts["F"] == 30  # oversampled to target
    assert counts["N"] == 40  # untouched