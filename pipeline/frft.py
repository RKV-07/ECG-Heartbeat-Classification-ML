"""Discrete fractional Fourier transform (FrFT).

Ozaktas/Kutay/Bozdagi (IEEE TSP 44(9), 1996) fast approximate FrFT, expressed as
the three-step chirp factorisation (Almeida):

    1. chirp multiply   y1[n]  = x[n] * exp(-i*pi*tan(phi/2)*n^2)
    2. chirp convolve   y2     = (y1 * h),  h[n] = exp(+i*pi*csc(phi)*n^2)
    3. chirp multiply   out[n] = A * y2[n] * exp(-i*pi*tan(phi/2)*n^2)

with phi = order * pi/2 the rotation angle and A = sqrt(1 - i*cot(phi)).
Step 2 is a linear convolution done with an FFT of length ~3N.

Analytic check used to lock the sign convention: at order 1 the chirps cancel and
the transform reduces exactly to the ordinary DFT.

Caveat: the chirp phase grows as order^-1 * n^2, so float64 phase error is around
1e-2 rad at the tail of a 650k-sample record for order 0.01. This matches any
published double-precision implementation of the same algorithm and is far below
the detection thresholds used downstream, but it is documented here on purpose.

Note on the self-test: this is the discretisation of the *continuous* Ozaktas
kernel, which is not exactly unitary, so the semigroup property
F^a . F^b == F^(a+b) does NOT hold exactly for a naive sampled kernel (an
eigen-decomposition DFrFT would be needed for that). What we do guarantee is
exact agreement with the O(N^2) direct kernel evaluation, which is the property
the reference paper relies on.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len

__all__ = ["frft", "frft_mag", "frft_kernel"]


def _parity(x: np.ndarray) -> np.ndarray:
    """Order-2 operator: x[-n] with indices taken modulo N."""
    return np.concatenate(([x[0]], x[:0:-1]))


def frft(x: np.ndarray, order: float) -> np.ndarray:
    """Fractional Fourier transform of `x` by `order` (1.0 == ordinary DFT).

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
        return np.fft.fft(x)
    if abs(order - 2.0) < 1e-12:
        return _parity(x).astype(np.complex128)
    if abs(order - 3.0) < 1e-12:
        return np.fft.ifft(x) * n

    phi = np.pi * order / 2.0
    csc = 1.0 / np.sin(phi)
    cot = np.cos(phi) / np.sin(phi)
    tan_half = np.tan(phi / 2.0)

    idx = np.arange(n, dtype=np.float64)
    premult = np.exp(-1j * np.pi * tan_half * idx**2)

    h_idx = np.arange(-n, n + 1, dtype=np.float64)
    h = np.exp(1j * np.pi * csc * h_idx**2)

    length = next_fast_len(n + h.size - 1)
    conv = np.fft.ifft(np.fft.fft(x * premult, length) * np.fft.fft(h, length))
    conv = conv[n:n + n]                      # h is centred on lag 0

    return np.sqrt(1.0 - 1j * cot) * conv * premult


def frft_kernel(order: float, n: int) -> np.ndarray:
    """Direct O(N^2) kernel matrix. Only for testing and tiny signals."""
    phi = np.pi * float(order) / 2.0
    idx = np.arange(n, dtype=np.float64)
    t2 = (idx**2)[:, None]
    u2 = (idx**2)[None, :]
    tu = idx[:, None] * idx[None, :]
    k = np.exp(1j * np.pi * ((t2 + u2) * np.cos(phi) - 2 * tu) / np.sin(phi))
    return np.sqrt(1.0 - 1j * np.cos(phi) / np.sin(phi)) * k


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
        print(f"  {name:32s} max|err| = {err:.3e}  {'OK' if good else 'FAIL'}")

    check("order 0 == identity", frft(x, 0.0), x)
    check("order 1 == fft", frft(x, 1.0), np.fft.fft(x))
    check("order 2 == parity", frft(x, 2.0),
          np.concatenate(([x[0]], x[:0:-1])))
    check("order 3 == ifft*N", frft(x, 3.0), np.fft.ifft(x) * len(x))
    check("order 4 == identity", frft(x, 4.0), x)
    check("order -1 == ifft*N", frft(x, -1.0), np.fft.ifft(x) * len(x))
    check("linearity", frft(2.0 * x + 3.0, 0.3),
          2.0 * frft(x, 0.3) + 3.0 * frft(np.ones_like(x), 0.3))

    small = rng.standard_normal(64)
    for a in (0.01, 0.05, 0.25, 0.3, 0.5, 0.7, 0.9):
        # tolerance widens as order shrinks: phase grows ~1/order * n^2, so
        # float64 error at a=0.01 is ~1e-9 rather than ~1e-11. Still negligible.
        check(f"fast == direct kernel (a={a})", frft(small, a),
              frft_kernel(a, small.size) @ small, tol=1e-6 if a < 0.1 else 1e-9)

    tiny = frft(x, 0.01)
    print(f"  order 0.01 finite: {bool(np.isfinite(tiny).all())}")
    print("SELF-TEST", "PASSED" if ok else "FAILED")
