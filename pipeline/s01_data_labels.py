"""Stage 01 - load annotations, map to AAMI superclasses, apply the DS1/DS2 split.

Output: artifacts/s01/beats.parquet
    record  str     MIT-BIH record id
    sample  int     annotation sample index
    symbol  str     original MIT-BIH beat symbol
    aami    str     N / S / V / F / Q
    split   str     DS1 / DS2  (paced records are excluded and never appear)

This stage is the gate for the whole pipeline: everything downstream reads its
output rather than re-reading the database, so patient-disjointness is decided
here and cannot be silently violated later.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from pipeline.common import (
    StageIO, aami_map, load_config, log, mitdb_records, parallel,
    pacing_records, read_annotations, resolve_records, split_records,
)

EXPECTED_COUNTS = {"DS1": 51021, "DS2": 49712}


def _record_beats(record: str, cfg: dict) -> list[dict]:
    sym2class, _ = aami_map(cfg)
    samples, symbols = read_annotations(cfg, record)
    rows = []
    for sample, symbol in zip(samples.tolist(), symbols):
        aami = sym2class.get(symbol)
        if aami is None:                      # non-beat annotation (pause, artefact)
            continue
        rows.append({"record": record, "sample": int(sample),
                     "symbol": symbol, "aami": aami})
    return rows


def run(cfg: dict) -> dict:
    io = StageIO("s01", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s01: cached, skipping")
        return _summary(io)

    ds1, ds2 = split_records(cfg)
    paced = set(pacing_records(cfg))
    split_of = {r: "DS1" for r in ds1} | {r: "DS2" for r in ds2}

    available = mitdb_records(cfg)
    missing = [r for r in list(split_of) + sorted(paced) if r not in available]
    if missing:
        raise FileNotFoundError(f"config lists records absent from mitdb: {missing}")

    records = resolve_records(cfg)            # 48, or the --records smoke subset
    rows = parallel(lambda r: _record_beats(r, cfg), records,
                    cfg["runtime"]["n_jobs"], "s01: reading annotations")

    beats = pd.DataFrame([row for chunk in rows for row in chunk])
    beats["split"] = beats["record"].map(split_of)   # paced -> NaN, dropped below
    excluded = sorted(set(beats.loc[beats["split"].isna(), "record"].unique()))
    beats = beats.dropna(subset=["split"]).reset_index(drop=True)
    beats["split"] = beats["split"].astype(str)
    beats["sample"] = beats["sample"].astype("int64")

    io.write_parquet(beats, "beats.parquet")
    io.mark(records=len(records), counts=beats.groupby("split").size().to_dict())
    log(f"s01: {len(beats):,} beats from {len(records)} records "
        f"(paced excluded: {excluded})")
    return _summary(io)


def _summary(io: StageIO) -> dict:
    beats = io.read_parquet("beats.parquet")
    counts = beats.groupby("split").size().to_dict()
    per_class = beats.groupby(["split", "aami"]).size().unstack(fill_value=0)
    log("s01: per-split beats " +
        ", ".join(f"{k}={v:,}" for k, v in sorted(counts.items())))
    log("s01: per-class\n" + per_class.to_string())
    return {"counts": counts, "per_class": per_class}


if __name__ == "__main__":
    run(load_config())
