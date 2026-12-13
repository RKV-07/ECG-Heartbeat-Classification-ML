"""Unit tests for stage 10 pure functions (offline)."""
import numpy as np

from pipeline.s10_statistics import ci_mean, mcnemar_p


def test_ci_mean_bounds():
    vals = [0.8, 0.82, 0.79, 0.81, 0.80]
    ci = ci_mean(vals)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    assert ci["n"] == 5


def test_mcnemar_p_range():
    y = np.array([0, 0, 1, 1, 0, 1])
    a = np.array([0, 0, 1, 1, 0, 1])
    b = np.array([0, 1, 1, 0, 0, 1])
    p = mcnemar_p(y, a, b)
    assert 0 <= p <= 1