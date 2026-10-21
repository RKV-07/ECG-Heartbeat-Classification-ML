"""Unit tests for stage 02 (DWT denoise, TERMA, fusion detection)."""
import numpy as np
import pytest

from pipeline.common import load_config
from pipeline.s02_denoise_detect import (
    blank_around, dwt_denoise, detect_pt, detect_r, frft_block_mag,
    moving_average, pulse_blocks,
)


@pytest.fixture()
def cfg():
    return load_config()


def synth_heartbeats(n=360 * 20, fs=360, rr_s=0.8, seed=0):
    """Clean spikes + P/T-like waves every rr_s seconds."""
    sig = np.zeros(n)
    beats = np.arange(rr_s * fs, n - 200, rr_s * fs).astype(int)
    for r in beats:
        sig[r - 3:r + 4] += [0.1, 0.6, 1.5, 2.0, 1.5, 0.6, 0.1]
        sig[r - 60:r - 50] += 0.3                      # P (physiological 0.15-0.25 mV)
        sig[r + 60:r + 90] += 0.4                      # T
    return sig, np.sort(beats)


def test_pulse_blocks_spans_true_runs():
    pulse = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1], dtype=bool)
    assert pulse_blocks(pulse) == [(1, 2), (5, 5), (9, 10)]


def test_pulse_blocks_handles_open_edges():
    assert pulse_blocks(np.array([1, 1, 0, 1], dtype=bool)) == [(0, 1), (3, 3)]
    assert pulse_blocks(np.array([0, 0], dtype=bool)) == []
    assert pulse_blocks(np.array([1], dtype=bool)) == [(0, 0)]


def test_moving_average_is_centered_flat():
    x = np.ones(100)
    x[50] = 100.0
    ma = moving_average(x, 11)
    assert ma[50] > 8                                  # spike lifts its own window
    assert ma[10] == pytest.approx(1.0, abs=1e-9)      # far from the spike


def test_dwt_denoise_rejects_high_frequency(cfg):
    fs = cfg["fs"]
    t = np.arange(4 * fs) / fs
    low = np.sin(2 * np.pi * 5 * t)                    # kept band (0.7-22.5 Hz)
    high = np.sin(2 * np.pi * 80 * t)                  # D1-D3 are dropped
    kept = dwt_denoise(low, cfg["dwt"])
    dropped = dwt_denoise(high, cfg["dwt"])
    assert np.abs(kept).mean() > 0.5 * np.abs(low).mean()
    assert np.abs(dropped).mean() < 0.05 * np.abs(high).mean()


def test_dwt_denoise_preserves_length(cfg):
    sig, _ = synth_heartbeats(n=360 * 30)
    assert dwt_denoise(sig, cfg["dwt"]).shape == sig.shape


def test_detect_r_finds_all_clean_beats(cfg):
    sig, beats = synth_heartbeats()
    mag = frft_block_mag(dwt_denoise(sig, cfg["dwt"]), cfg)
    det = np.asarray([p for p, _ in detect_r(mag, cfg)], int)
    hits = sum(any(abs(d - b) <= 11 for d in det) for b in beats)
    assert hits >= 0.95 * len(beats)
    assert len(det) <= 1.1 * len(beats)                # no over-detection storm


def test_detect_pt_assigns_p_before_and_t_after(cfg):
    sig, beats = synth_heartbeats()
    den = dwt_denoise(sig, cfg["dwt"])
    r = np.asarray([p for p, _ in detect_r(frft_block_mag(den, cfg), cfg)], int)
    blanked = frft_block_mag(blank_around(den, r, cfg), cfg)
    p, t = detect_pt(blanked, r, cfg)
    assert len(p) >= 0.5 * len(r)
    assert len(t) >= 0.5 * len(r)
    if p:
        assert all(s < r[-1] for s, _ in p)
    if t:
        assert all(s > r[0] for s, _ in t)


def test_blank_around_zeroes_qrs(cfg):
    sig, beats = synth_heartbeats()
    den = dwt_denoise(sig, cfg["dwt"])
    r = np.asarray([beats[0]])
    blanked = blank_around(den, r, cfg)
    span = blanked[r[0] - 30:r[0] + 61]
    assert span.size == 91 and np.all(span == 0.0)


def test_frft_block_mag_shape_and_finiteness(cfg):
    sig, _ = synth_heartbeats(n=4096 + 100)            # partial trailing block
    mag = frft_block_mag(sig, cfg)
    assert mag.shape == sig.shape
    assert np.isfinite(mag).all()
