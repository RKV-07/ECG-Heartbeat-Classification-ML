"""Unit tests for stage 03 matching and stage 04 features (offline)."""
import numpy as np
import pytest

from pipeline.s03_segment import match_detections
from pipeline.s04_features import FEATURES, compute_features


def test_match_detections_pairs_within_tolerance():
    det = np.array([100, 400])
    anns = np.array([105, 390, 700])
    pairs = match_detections(det, anns, tol=11)
    assert pairs == [(100, 0), (400, 1)]


def test_match_detections_drops_unmatched():
    det = np.array([50, 100, 1000])
    anns = np.array([105])
    assert match_detections(det, anns, tol=11) == [(100, 0)]


def test_match_detections_annotation_used_once():
    det = np.array([100, 108])
    anns = np.array([105])
    assert len(match_detections(det, anns, tol=11)) == 1


def _synthetic_segments(n_beats=6, pre=72, post=144, fs=360):
    rng = np.random.default_rng(1)
    rr = fs // 2                                    # 500 ms spacing
    sample_det = np.arange(n_beats, dtype=np.int64) * rr + 1000
    seg = np.zeros((n_beats, pre + post), dtype=np.float32)
    for k, r in enumerate(sample_det):
        seg[k, pre] = 2.0                           # R apex at the anchor
        seg[k, pre + 60:pre + 80] = 0.5             # T wave
    seg += rng.normal(0, 0.01, seg.shape).astype(np.float32)
    return seg, sample_det


def test_compute_features_row_count_and_columns():
    seg, sample_det = _synthetic_segments()
    feats = compute_features(seg, sample_det, fs=360)
    assert list(feats.columns) == FEATURES
    assert len(feats) == len(sample_det)


def test_compute_features_nan_free_on_interior_rows():
    seg, sample_det = _synthetic_segments()
    feats = compute_features(seg, sample_det, fs=360)
    assert feats.iloc[1:-1][FEATURES].notna().all().all()
    assert np.isnan(feats["rr_prev"].iloc[0])       # first row carries NaN by design


def test_compute_features_rr_values():
    seg, sample_det = _synthetic_segments()
    feats = compute_features(seg, sample_det, fs=360)
    assert feats["rr_next"].iloc[0] == pytest.approx(0.5)
    assert feats["rr_prev"].iloc[-1] == pytest.approx(0.5)


def test_r_amp_sits_at_the_anchor():
    seg, sample_det = _synthetic_segments()
    feats = compute_features(seg, sample_det, fs=360)
    assert np.allclose(feats["r_amp"], 2.0, atol=0.05)


def test_features_list_matches_contract():
    assert len(FEATURES) == 20
    assert FEATURES[0:3] == ["rr_prev", "rr_next", "rr_ratio"]
