"""Unit tests for the fractional Fourier transform."""
import numpy as np

from pipeline.frft import frft, frft_kernel, frft_mag


def test_order_zero_is_identity():
    x = np.array([1.0, -2.0, 3.0])
    np.testing.assert_allclose(frft(x, 0.0), x)


def test_order_one_matches_normalized_fft():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(frft(x, 1.0), np.fft.fft(x) / np.sqrt(x.size))


def test_order_two_is_parity():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(frft(x, 2.0), np.array([1.0, 4.0, 3.0, 2.0]))


def test_negative_order_matches_inverse_fft():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(frft(x, -1.0), np.fft.ifft(x) * np.sqrt(x.size))


def test_empty_signal_returns_empty_complex_array():
    out = frft(np.array([]), 0.3)
    assert out.size == 0
    assert np.issubdtype(out.dtype, np.complexfloating)


def test_fast_path_matches_direct_kernel_at_small_order():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(64)
    np.testing.assert_allclose(
        frft(x, 0.01), frft_kernel(0.01, x.size) @ x, rtol=1e-6, atol=1e-6)


def test_roundtrip_recovers_smooth_signal():
    x = np.exp(-0.5 * ((np.arange(512) - 256) / 16.0) ** 2)
    back = frft(frft(x, 0.25), 3.75)
    np.testing.assert_allclose(
        back / np.linalg.norm(back), x / np.linalg.norm(x), atol=0.05)


def test_frft_mag_is_real_and_nonnegative():
    x = np.array([1.0, 0.0, -1.0, 0.0])
    mag = frft_mag(x, 0.3)
    assert np.isrealobj(mag)
    assert np.all(mag >= 0.0)
