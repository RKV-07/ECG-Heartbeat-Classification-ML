"""Unit tests for shared config, hashing, and stage IO helpers."""
from pathlib import Path

import pytest

from pipeline.common import StageIO, aami_map, hash_id, load_config

AAMI = {"N": "NLRej", "S": "AJSa", "V": "VE", "F": "Ff", "Q": "/Q"}


def test_aami_map_returns_symbol_map_and_class_order():
    sym2class, order = aami_map({"aami": AAMI})
    assert order == ["N", "S", "V", "F", "Q"]
    assert sym2class["L"] == "N"
    assert sym2class["A"] == "S"
    assert sym2class["/"] == "Q"


def test_hash_id_is_key_order_independent():
    assert hash_id({"a": 1, "b": 2}) == hash_id({"b": 2, "a": 1})
    assert hash_id({"a": 1}) != hash_id({"a": 2})


def test_load_config_applies_record_override():
    cfg = load_config(records=["100", "101"], n_jobs=1)
    assert cfg["runtime"]["records"] == ["100", "101"]
    assert cfg["runtime"]["n_jobs"] == 1
    assert Path(cfg["paths"]["mitdb"]).is_absolute()


def test_stage_io_marks_artifact_fresh(tmp_path):
    cfg = {
        "paths": {"artifacts": str(tmp_path / "artifacts"),
                  "outputs": str(tmp_path / "outputs")},
        "runtime": {"force": False},
    }
    io = StageIO("test", cfg)
    assert not io.fresh
    io.mark()
    assert io.fresh
    assert StageIO("test", cfg).fresh


def test_stage_io_rejects_path_traversal(tmp_path):
    cfg = {
        "paths": {"artifacts": str(tmp_path / "artifacts"),
                  "outputs": str(tmp_path / "outputs")},
        "runtime": {"force": False},
    }
    io = StageIO("test", cfg)
    with pytest.raises(ValueError):
        io.path("..")
    with pytest.raises(ValueError):
        io.path("nested/file.parquet")


def test_apply_calibration_identity_and_renormalize():
    import numpy as np
    from pipeline.common import apply_calibration

    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]])
    classes = ["F", "N", "V"]
    # None calibrator -> identity
    assert np.allclose(apply_calibration(proba, classes, None), proba)

    class _Iso:
        def __init__(self, lo, hi):
            self.lo, self.hi = lo, hi

        def predict(self, x):
            return np.clip(x, self.lo, self.hi)

    cal = {"classes": classes,
           "calibrators": [_Iso(0.0, 0.5), _Iso(0.0, 1.0), _Iso(0.0, 1.0)]}
    out = apply_calibration(proba, classes, cal)
    assert np.all(out.sum(axis=1) == pytest.approx(1.0))
    assert (out >= 0).all()
    # F proba clipped 0.7 -> 0.5, then row renormalized: 0.5 / (0.5+0.2+0.1)
    assert out[0, 0] == pytest.approx(0.625)
