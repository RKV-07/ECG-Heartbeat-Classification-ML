"""Unit tests for stage 07 pure functions (offline)."""
import pytest
import pandas as pd

from pipeline.s07_xai_selection import selection_frequency, stable_subset


def test_selection_frequency_range():
    subsets = [["a", "b"], ["a", "c"], ["b", "c"]]
    df = selection_frequency(subsets, ["a", "b", "c"])
    assert set(df.columns) == {"feature", "frequency"}
    assert (df["frequency"] >= 0).all() and (df["frequency"] <= 1).all()
    assert df[df["feature"] == "a"]["frequency"].iloc[0] == pytest.approx(2 / 3)


def test_stable_subset_threshold():
    df = pd.DataFrame({"feature": ["a", "b", "c"],
                        "frequency": [1.0, 0.5, 0.2]})
    assert stable_subset(df, 0.6) == ["a"]
    assert stable_subset(df, 0.1) == ["a", "b", "c"]