"""Unit tests for stage 13 pure functions (offline)."""
import numpy as np

from pipeline.s13_shap_interpretation import top_features


def test_top_features_length():
    sv = np.abs(np.random.default_rng(0).normal(size=(5, 4)))
    cols = ["a", "b", "c", "d"]
    top = top_features(sv, cols, k=2)
    assert len(top) == 2
    assert all(f in cols for f in top)