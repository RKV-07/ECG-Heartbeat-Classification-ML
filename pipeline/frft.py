"""Discrete fractional Fourier transform (FrFT).

Ozaktas/Kutay/Bozdagi (IEEE TSP 44(9), 1996) fast approximate FrFT, expressed as
the three-step chirp factorisation (Almeida):

    1. chirp multiply   y1[n]  = x[n] * exp(-i*pi*tan(phi/2)*n^2/N)
    2. chirp convolve   y2     = (y1 * h),  h[k] = exp(+i*pi*csc(phi)*k^2/N)
    3. chirp multiply   out[n] = A * y2[n] * exp(-i*pi*tan(phi/2)*n^2/N)

with phi = order*pi/2 and A = sqrt(1 - i*cot(phi))/sqrt(N). Step 2 is a linear
convolution done with one FFT of length ~N + 2K.

Two discretisation choices are easy to get wrong; both are fixed here.

* Sampling grid. Matching the ordinary DFT at order 1 pins the sample spacing to
  t = n/sqrt(N) (unit-duration signal), so every chirp phase carries a 1/N
  factor. Without it the kernel phase advances by hundreds of radians per
  sample, and the "transform" of an ECG record is convolution noise:
  corr(|FrFT x|, |x|) measured 0.0045 instead of ~1 at order 0.01.
* Lag truncation. The lag-chirp phase step is 2*pi*k*csc(phi)/N and crosses pi
  at k = N*|sin(phi)|/2; past that the samples no longer represent the
  continuous kernel. The tail's true contribution there is O(1/pi) by stationary
  phase (never above 4% of the coherent core on the records we use), while the
  aliased samples sum incoherently to ~sqrt(N) of spurious energy. The
  convolution kernel is therefore cut at K = max(1, floor(N*|sin(phi)|/2)).
* Scale. The stationary-phase core of the transform is ~sqrt(N*tan(phi))
  samples wide, so at fixed order the mixing width grows with record length:
  whole-record order 0.01 on 650k samples diffracts over ~100 samples instead
  of rotating the signal in place (measured corr(|y|,|x|) = 0.25). Block-wise
  application (frft.block_samples in config.yaml) keeps the width at a few
  samples; s02 relies on that.

Normalisation is the unitary one. The closed form is singular at integer orders
(tan/csc blow up), so the endpoints are defined by continuity of the family
F^a . F^(4-a) = I:

    0 -> identity   1 -> fft/sqrt(N)   2 -> time reversal
    3 -> ifft*sqrt(N)   4 -> identity

The Riemann sum is only approximate: round-trip F^(4-a).F^a error at n=4096 is
under 5% and falls as n grows, which the self-test asserts instead of 1e-8.

Float64 note: the chirp phase grows as order^-1 * n^2, so at order 0.01 on a
650k-sample record the largest phase is ~1.3e8 rad, i.e. ~1e-8 rad of rounding.
Far below every threshold used downstream.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len

__all__ = ["frft", "frft_mag", "frft_kernel"]


def _parity(x: np.ndarray) -> np.ndarray:
    """Order-2 operator: x[-n] with indices taken modulo N."""
    return np.concatenate(([x[0]], x[:0:-1]))


def _kernel_half_len(n: int, phi: float) -> int:
    """Largest lag whose chirp samples stay above Nyquist (see module docstring)."""
    return max(1, int(n * abs(np.sin(phi)) / 2.0))


def frft(x: np.ndarray, order: float) -> np.ndarray:
    """Fractional Fourier transform of `x` by `order` (1.0 == fft/sqrt(N)).

    Order is reduced modulo 4; negative orders are accepted. The output is
    complex and its length equals len(x).
    """
    x = np.asarray(x)
    n = x.size
    if n == 0:
        return x.astype(np.complex128, copy=True)

    order = float(order) % 4.0
    if order < 1e-12 or abs(order - 4.0) < 1e-12:
        return x.astype(np.complex128, copy=True)
    if abs(order - 1.0) < 1e-12:
        return np.fft.fft(x) / np.sqrt(n)
    if abs(order - 2.0) < 1e-12:
        return _parity(x).astype(np.complex128)
    if abs(order - 3.0) < 1e-12:
        return np.fft.ifft(x) * np.sqrt(n)

    phi = np.pi * order / 2.0
    csc = 1.0 / np.sin(phi)
    cot = np.cos(phi) / np.sin(phi)
    tan_half = np.tan(phi / 2.0)
    k_max = _kernel_half_len(n, phi)

    idx = np.arange(n, dtype=np.float64)
    premult = np.exp(-1j * np.pi * tan_half * idx**2 / n)

    k_idx = np.arange(-k_max, k_max + 1, dtype=np.float64)
    h = np.exp(1j * np.pi * csc * k_idx**2 / n)

    length = next_fast_len(n + h.size - 1)
    conv = np.fft.ifft(np.fft.fft(x * premult, length) * np.fft.fft(h, length))
    conv = conv[k_max:k_max + n]

    return np.sqrt(1.0 - 1j * cot) * conv * premult / np.sqrt(n)


def frft_kernel(order: float, n: int) -> np.ndarray:
    """Direct O(N^2) kernel matrix. Only for testing and tiny signals."""
    phi = np.pi * float(order) / 2.0
    k_max = _kernel_half_len(n, phi)
    idx = np.arange(n, dtype=np.float64)
    k = np.zeros((n, n), dtype=np.complex128)
    for lag in range(-k_max, k_max + 1):
        lo, hi = max(0, -lag), min(n, n - lag)
        if lo >= hi:
            continue
        row = np.arange(lo, hi)
        col = row + lag
        k[row, col] = np.exp(
            1j * np.pi * ((idx[row]**2 + idx[col]**2) * np.cos(phi)
                          - 2 * idx[row] * idx[col])
            / np.sin(phi) / n)
    return np.sqrt(1.0 - 1j * np.cos(phi) / np.sin(phi)) * k / np.sqrt(n)


def frft_mag(x: np.ndarray, order: float) -> np.ndarray:
    """Real magnitude of the FrFT - what the TERMA stage thresholds on."""
    return np.abs(frft(x, order))


if __name__ == "__main__":                      # self-test, run directly
    rng = np.random.default_rng(0)
    x = rng.standard_normal(512)
    ok = True

    def check(name: str, got, want, tol: float = 1e-8) -> None:
        global ok
        err = float(np.max(np.abs(got - want)))
        good = err < tol
        ok = ok and good
        print(f"  {name:40s} max|err| = {err:.3e}  {'OK' if good else 'FAIL'}")

    n = x.size
    check("order 0 == identity", frft(x, 0.0), x)
    check("order 1 == fft/sqrt(N)", frft(x, 1.0), np.fft.fft(x) / np.sqrt(n))
    check("order 2 == parity", frft(x, 2.0),
          np.concatenate(([x[0]], x[:0:-1])))
    check("order 3 == ifft*sqrt(N)", frft(x, 3.0), np.fft.ifft(x) * np.sqrt(n))
    check("order 4 == identity", frft(x, 4.0), x)
    check("order -1 == ifft*sqrt(N)", frft(x, -1.0), np.fft.ifft(x) * np.sqrt(n))
    check("linearity", frft(2.0 * x + 3.0, 0.3),
          2.0 * frft(x, 0.3) + 3.0 * frft(np.ones_like(x), 0.3), tol=1e-6)

    small = rng.standard_normal(64)
    for a in (0.01, 0.05, 0.25, 0.3, 0.5, 0.7, 0.9):
        # tolerance widens as order shrinks: phase grows ~1/order * n^2, so
        # float64 error at a=0.01 is ~1e-9 rather than ~1e-11. Still negligible.
        check(f"fast == direct kernel (a={a})", frft(small, a),
              frft_kernel(a, small.size) @ small, tol=1e-6 if a < 0.1 else 1e-9)

    # Riemann-quadrature error, shrinks with n: ~5% worst case at n=4096
    wide = np.exp(-0.5 * ((np.arange(4096) - 2048) / 64.0) ** 2)
    noise = rng.standard_normal(4096)
    for a in (0.01, 0.25, 0.5, 1.75):
        back = frft(frft(wide, a), 4.0 - a)
        check(f"roundtrip smooth F^(4-a).F^a (a={a})",
              back / np.linalg.norm(back), wide / np.linalg.norm(wide), tol=0.05)
        back = frft(frft(noise, a), 4.0 - a)
        check(f"roundtrip white F^(4-a).F^a (a={a})",
              back / np.linalg.norm(back), noise / np.linalg.norm(noise), tol=0.05)

    smooth = np.exp(-0.5 * ((np.arange(4096) - 2048) / 64.0) ** 2)
    rot = frft(smooth, 0.01)
    corr = float(np.corrcoef(np.abs(rot), smooth)[0, 1])
    gain = float(np.linalg.norm(rot) / np.linalg.norm(smooth))
    good = corr > 0.99 and abs(gain - 1.0) < 0.06
    ok = ok and good
    print(f"  {'small order rotates smooth signal (a=0.01)':40s} "
          f"corr = {corr:.6f} gain = {gain:.4f}  {'OK' if good else 'FAIL'}")

    tiny = frft(x, 0.01)
    print(f"  order 0.01 finite: {bool(np.isfinite(tiny).all())}")
    print("SELF-TEST", "PASSED" if ok else "FAILED")
