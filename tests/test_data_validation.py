"""Unit tests for pure data-validation checks."""
import numpy as np
import pandas as pd

from data_validation import (
    FEATURES,
    STRUCTURAL_LEAKAGE,
    check_imbalance,
    check_outliers,
    check_variance,
)


def test_imbalance_flags_ratio_above_threshold():
    df = pd.DataFrame({"class": ["N"] * 100 + ["F"]})
    out = check_imbalance(df)
    assert out["status"] == "WARN"
    assert out["worst_ratio"] == 100.0


def test_imbalance_passes_balanced_classes():
    df = pd.DataFrame({"class": ["N", "S", "V", "F", "Q"] * 10})
    out = check_imbalance(df)
    assert out["status"] == "PASS"
    assert out["worst_ratio"] == 1.0


def test_variance_flags_constant_column():
    X = pd.DataFrame({"constant": [1.0] * 20, "varying": np.arange(20.0)})
    out = check_variance(X)
    assert "constant" in out["near_zero_variance_features"]


def test_outliers_flags_heavy_tail():
    X = pd.DataFrame({"spiky": [0.0] * 100 + [100.0] * 10})
    out = check_outliers(X)
    assert "spiky" in out["flagged_features"]


def test_outliers_passes_uniform_data():
    X = pd.DataFrame({"uniform": np.arange(100.0)})
    out = check_outliers(X)
    assert out["status"] == "PASS"


def test_feature_set_matches_documented_width():
    assert len(FEATURES) == 20


def test_structural_leakage_is_rr_next():
    assert STRUCTURAL_LEAKAGE == {"rr_next"}
