"""Unit and integration tests for stage 01 labels and split."""
from pathlib import Path

import pytest

from pipeline.common import load_config, pacing_records, split_records
from pipeline.s01_data_labels import EXPECTED_COUNTS


def test_expected_counts_match_published_partition():
    assert EXPECTED_COUNTS == {"DS1": 51021, "DS2": 49712}


def test_split_is_patient_disjoint():
    cfg = load_config()
    ds1, ds2 = split_records(cfg)
    assert set(ds1).isdisjoint(ds2)


def test_paced_records_are_not_in_either_split():
    cfg = load_config()
    ds1, ds2 = split_records(cfg)
    assert set(pacing_records(cfg)).isdisjoint(set(ds1) | set(ds2))


@pytest.mark.integration
def test_record_beats_maps_annotations_to_aami():
    cfg = load_config()
    if not (Path(cfg["paths"]["mitdb"]) / "RECORDS").exists():
        pytest.skip("mitdb/ is not present")

    from pipeline.s01_data_labels import _record_beats

    rows = _record_beats("100", cfg)
    assert rows
    assert {row["aami"] for row in rows} <= {"N", "S", "V", "F", "Q"}
