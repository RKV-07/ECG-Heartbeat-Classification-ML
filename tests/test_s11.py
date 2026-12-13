"""Unit tests for stage 11 pure functions (offline)."""
import numpy as np

from pipeline.s11_robustness import add_awgn, snr_levels


def test_add_awgn_shape_and_finite():
    sig = np.ones(100)
    out = add_awgn(sig, 10.0)
    assert out.shape == sig.shape
    assert np.isfinite(out).all()


def test_snr_levels():
    lv = snr_levels()
    assert lv == [0, 5, 10, 15, 20]
    assert all(isinstance(x, int) for x in lv)