"""Unit tests for stage 09 pure functions (offline)."""

from pipeline.s09_ablation import ablation_table, make_ablation_rows


def test_ablation_table_columns():
    rows = make_ablation_rows("lgbm", 0.9, 0.85, 14, 8)
    df = ablation_table(rows)
    assert set(df.columns) >= {"model", "variant", "balanced_accuracy", "n_features"}
    assert len(df) == 2


def test_make_ablation_rows_values():
    rows = make_ablation_rows("rf", 0.8, 0.78, 14, 8)
    assert rows[0]["variant"] == "all_features"
    assert rows[1]["variant"] == "shap_selected"