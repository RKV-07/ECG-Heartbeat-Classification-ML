"""Stage 03 - beat segments anchored on DETECTED R peaks, labeled by .atr.

Output: artifacts/s03/segments.npz
    record      (n,)    str    MIT-BIH record id
    sample_det  (n,)    i8     detected R sample = segment anchor
    ann_sample  (n,)    i8     matched annotation sample
    symbol      (n,)    str    matched annotation symbol
    aami        (n,)    str    AAMI superclass from the symbol
    split       (n,)    str    DS1 / DS2 (patient-level; paced records absent)
    has_p/has_t (n,)    bool   s02 assigned a P / T wave inside the window
    seg         (n,216) f32    raw-lead window: 72 samples before / 144 after

Contract (locked 2026-10-13): the anchor is the DETECTED fusion R peak, not
the annotation. Each detection is matched to the nearest annotation within the
30 ms tolerance (greedy one-to-one); unmatched detections are dropped without a
label. The detector is therefore load-bearing end-to-end, Paper 1 style.

Edge QC: a segment is kept only when its full 216-sample window lies inside the
record AND the anchor sits at least beat.qc_max_drop_ms from the edges.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from pipeline.common import (
    StageIO, aami_map, load_config, log, parallel, read_annotations, read_lead,
    resolve_records, split_records,
)


# matching


def match_detections(det: np.ndarray, anns: np.ndarray,
                     tol: int) -> list[tuple[int, int]]:
    """Greedy one-to-one pairs within tol: [(detection_sample, ann_index), ...].

    `det` is walked in ascending order; every annotation is used at most once.
    """
    det = np.sort(np.asarray(det, dtype=np.int64))
    anns = np.asarray(anns, dtype=np.int64)
    used: set[int] = set()
    pairs = []
    for r in det:
        lo = int(np.searchsorted(anns, r - tol, side="left"))
        hi = int(np.searchsorted(anns, r + tol, side="right"))
        best_j, best_dist = None, tol + 1
        for j in range(lo, hi):
            if j in used:
                continue
            dist = abs(int(anns[j]) - int(r))
            if dist < best_dist:
                best_j, best_dist = j, dist
        if best_j is not None:
            used.add(best_j)
            pairs.append((int(r), best_j))
    return pairs


# segmentation


def _segment_record(record: str, cfg: dict, peaks_by_record: dict) -> dict:
    sym2class, _ = aami_map(cfg)
    ann_samples, ann_symbols = read_annotations(cfg, record)
    fs = cfg["fs"]
    tol = max(1, round(fs * cfg["detection"]["tolerance_ms"] / 1000))
    pre = cfg["beat"]["pre_ms"] * fs // 1000
    post = cfg["beat"]["post_ms"] * fs // 1000
    qc = cfg["beat"]["qc_max_drop_ms"] * fs // 1000

    sig = read_lead(cfg, record)
    n = sig.size
    det_samples = np.sort(peaks_by_record["R"])
    p_rows = peaks_by_record["P"]
    t_rows = peaks_by_record["T"]

    out = {"record": [], "sample_det": [], "ann_sample": [], "symbol": [],
           "aami": [], "split": [], "has_p": [], "has_t": []}
    segs: list[np.ndarray] = []
    for det_sample, j in match_detections(det_samples, ann_samples, tol):
        symbol = ann_symbols[j]
        aami = sym2class.get(symbol)
        lo, hi = det_sample - pre, det_sample + post
        if (aami is None                      # non-beat annotation, no label
                or lo < 0 or hi > n           # window exceeds the record
                or det_sample < qc or det_sample > n - 1 - qc):
            continue
        out["record"].append(record)
        out["sample_det"].append(int(det_sample))
        out["ann_sample"].append(int(ann_samples[j]))
        out["symbol"].append(symbol)
        out["aami"].append(aami)
        out["has_p"].append(bool(np.logical_and(p_rows > lo, p_rows < hi).any()))
        out["has_t"].append(bool(np.logical_and(t_rows > lo, t_rows < hi).any()))
        segs.append(sig[lo:hi])
    seg_array = np.asarray(segs, dtype=np.float32)
    return out | {"seg": seg_array}


# stage


def run(cfg: dict) -> dict:
    io = StageIO("s03", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s03: cached, skipping")
        return _summary(io)

    peaks = StageIO("s02", cfg).read_parquet("peaks.parquet")
    records = resolve_records(cfg)
    ds1, ds2 = split_records(cfg)
    split_of = {r: "DS1" for r in ds1} | {r: "DS2" for r in ds2}
    paced = [r for r in records if r not in split_of]
    records = [r for r in records if r in split_of]
    if paced:
        log(f"s03: paced records excluded from segmentation: {sorted(paced)}")

    def job(record: str) -> dict:
        block = peaks.loc[peaks["record"] == record]
        by_kind = {k: np.sort(block.loc[block["kind"] == k, "sample"].to_numpy(dtype=np.int64))
                   for k in ("R", "P", "T")}
        return _segment_record(record, cfg, by_kind)

    chunks = parallel(job, records, cfg["runtime"]["n_jobs"], "s03: segmenting")
    parts = [c for c in chunks if c["seg"].size and c["record"][0] in split_of]
    if not parts:
        raise RuntimeError("s03: no segments - run s02 first or widen --records")

    keys = [k for k in parts[0] if k != "seg"]
    data = {k: np.concatenate([c[k] for c in parts]) for k in keys}
    data["split"] = np.asarray([split_of[r] for r in data["record"]])
    data["has_p"] = data["has_p"].astype(bool)
    data["has_t"] = data["has_t"].astype(bool)
    segs = np.concatenate([c["seg"] for c in parts])
    io.write_npz("segments.npz", seg=segs, **data)
    io.mark(records=len(records), segments=int(segs.shape[0]))
    return _summary(io)


def _summary(io: StageIO) -> dict:
    npz = np.load(io.path("segments.npz"), allow_pickle=False)
    counts = pd.Series(npz["aami"]).value_counts().to_dict()
    log(f"s03: {len(npz['seg']):,} segments; per-class "
        + ", ".join(f"{k}={v:,}" for k, v in sorted(counts.items())))
    return {"segments": int(len(npz["seg"])), "per_class": counts}


if __name__ == "__main__":
    run(load_config())
