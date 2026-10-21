"""Unit tests for stage 02b scoring and the benchmark protocol helpers."""
import numpy as np

from pipeline.common import load_config
from pipeline.s02b_detector_bench import greedy_match


def test_exact_alignment_is_perfect():
    ref = np.array([100, 200, 300])
    assert greedy_match(ref, np.array([100, 200, 300]), 11) == (3, 0, 0)


def test_within_tolerance_counts_tp():
    ref = np.array([100, 200])
    det = np.array([107, 195])
    assert greedy_match(ref, det, 11) == (2, 0, 0)


def test_beyond_tolerance_counts_fp_fn():
    ref = np.array([100])
    det = np.array([130])
    assert greedy_match(ref, det, 11) == (0, 1, 1)


def test_greedy_is_one_to_one():
    ref = np.array([100])
    det = np.array([95, 105])                  # both within 11 of the ref
    tp, fp, fn = greedy_match(ref, det, 11)
    assert tp == 1 and fp == 1 and fn == 0


def test_nearest_wins_on_ties():
    ref = np.array([100])
    det = np.array([90, 100])                  # 100 is nearest, 90 must survive
    tp, fp, fn = greedy_match(ref, det, 11)
    assert tp == 1 and fp == 1 and fn == 0


def test_empty_detection_or_reference():
    assert greedy_match(np.array([50]), np.array([], int), 11) == (0, 0, 1)
    assert greedy_match(np.array([], int), np.array([50]), 11) == (0, 1, 0)


def test_tolerance_matches_config():
    cfg = load_config()
    tol = round(cfg["fs"] * cfg["detection"]["tolerance_ms"] / 1000)
    assert tol == 11
