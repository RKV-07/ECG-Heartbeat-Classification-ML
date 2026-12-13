"""Unit tests for stage 12 pure functions (offline)."""
import pandas as pd

from pipeline.s12_error_analysis import error_rate, confusion_slices


def test_error_rate():
    assert error_rate(2, 10) == 0.2
    assert error_rate(0, 5) == 0.0
    assert error_rate(3, 0) == 0.0


def test_confusion_slices():
    df = pd.DataFrame({"true": ["N", "N", "V"], "pred": ["N", "V", "V"]})
    sl = confusion_slices(df)
    assert "count" in sl.columns
    assert sl["count"].sum() == 3