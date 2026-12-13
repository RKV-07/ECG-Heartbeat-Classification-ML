"""Unit tests for stage 08 pure functions (offline)."""
import numpy as np

from pipeline.s08_eval import metric_block, normalized_confusion


def test_metric_block_keys():
    y = np.array(["N", "N", "V", "V"])
    pred = np.array(["N", "V", "V", "V"])
    classes = ["N", "V"]
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9]])
    m = metric_block(y, pred, proba, classes)
    assert "balanced_accuracy" in m and "macro_f1" in m
    assert 0 <= m["balanced_accuracy"] <= 1


def test_normalized_confusion_rows_sum():
    y = np.array(["N", "N", "V", "V"])
    pred = np.array(["N", "V", "V", "V"])
    cm = normalized_confusion(y, pred, ["N", "V"])
    assert cm.shape == (2, 2)
    assert np.allclose(cm.sum(axis=1), 1.0)