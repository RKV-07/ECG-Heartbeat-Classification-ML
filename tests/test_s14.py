"""Unit tests for stage 14 pure functions (offline)."""
import pandas as pd

from pipeline.s14_deliverables import model_card_text, inference_demo_script, results_table_tex


def test_model_card_nonempty():
    card = model_card_text(None, 8, 1000)
    assert "Model Card" in card
    assert len(card) > 50


def test_inference_demo_script_contains_predict():
    s = inference_demo_script()
    assert "predict" in s
    assert "joblib" in s


def test_results_table_tex():
    df = pd.DataFrame({"a": [1.0], "b": [2.0]})
    tex = results_table_tex(df)
    assert isinstance(tex, str)
    assert len(tex) > 0