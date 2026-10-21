"""Stage 04 - the 20 handcrafted features per beat (Paper 1 style).

Output: artifacts/s04/features.parquet
    record, sample_det, ann_sample, symbol, aami, split  (identity columns)
    + 20 numeric features computed on the raw-lead segment:
        rr_prev, rr_next, rr_ratio, qrs_width, r_amp, p2p, max_upslope,
        max_downslope, energy, zcr, mean_amp, std_amp, skewness, kurtosis,
        qrs_area, t_amp, pre_mean, rel_r_amp, crest, diff_energy

Input: artifacts/s03/segments.npz (72/144 raw-lead windows around detected R).

NaN-free contract: rr_prev / rr_next of a record's first and last matched beat
are undefined, so per record the first and last segment are dropped (the beat
table itself keeps interior rows only, where both RR neighbours exist).

Ported from data_validation.py:build_features (kept as the validated reference);
the differences are the segment source (detected anchors, not annotations) and
the NaN-free first/last-beat rule. rr_next stays in the table as the documented
structural leakage feature (unavailable at beat-time inference).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from pipeline.common import StageIO, load_config, log

FEATURES = [
    "rr_prev", "rr_next", "rr_ratio", "qrs_width", "r_amp", "p2p",
    "max_upslope", "max_downslope", "energy", "zcr", "mean_amp", "std_amp",
    "skewness", "kurtosis", "qrs_area", "t_amp", "pre_mean", "rel_r_amp",
    "crest", "diff_energy",
]


def compute_features(seg: np.ndarray, sample_det: np.ndarray, fs: int) -> pd.DataFrame:
    """Feature table for one record's segments (row order preserved)."""
    pre = seg.shape[1] // 3                      # 72 of 216: third before the R
    x = seg.astype(np.float64)
    pre_mean = x[:, :pre].mean(axis=1)
    centered = x - pre_mean[:, None]
    abs_c = np.abs(centered)
    mean_amp = x.mean(axis=1)
    deriv = np.diff(x, axis=1)
    sign_flip = np.signbit(x - mean_amp[:, None])
    zcr = (sign_flip[:, 1:] != sign_flip[:, :-1]).sum(axis=1) / (x.shape[1] - 1)
    rms = np.sqrt((x**2).mean(axis=1) + 1e-12)
    rr = np.diff(sample_det) / float(fs)         # seconds; s02 grid
    rr_prev = np.concatenate(([np.nan], rr))
    rr_next = np.concatenate((rr, [np.nan]))
    return pd.DataFrame({
        "rr_prev": rr_prev,
        "rr_next": rr_next,
        "rr_ratio": rr_prev / (rr_next + 1e-9),
        "qrs_width": (abs_c >= 0.2 * abs_c.max(axis=1, keepdims=True)).sum(axis=1),
        "r_amp": x[:, pre], "p2p": x.max(axis=1) - x.min(axis=1),
        "max_upslope": deriv.max(axis=1), "max_downslope": deriv.min(axis=1),
        "energy": (x**2).sum(axis=1), "zcr": zcr,
        "mean_amp": mean_amp, "std_amp": x.std(axis=1),
        "skewness": skew(x, axis=1), "kurtosis": kurtosis(x, axis=1),
        "qrs_area": abs_c.sum(axis=1), "t_amp": x[:, pre + 108],
        "pre_mean": pre_mean, "rel_r_amp": x[:, pre] - pre_mean,
        "crest": abs_c.max(axis=1) / rms,
        "diff_energy": (deriv**2).sum(axis=1),
    })


def run(cfg: dict) -> dict:
    io = StageIO("s04", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s04: cached, skipping")
        return _summary(io)

    npz = np.load(StageIO("s03", cfg).path("segments.npz"), allow_pickle=False)
    segs, sample_det = npz["seg"], npz["sample_det"]
    records = npz["record"].astype(str)

    frames = []
    for record in pd.unique(records):
        idx = np.flatnonzero(records == record)
        feats = compute_features(segs[idx], sample_det[idx], cfg["fs"])
        # NaN-free: first/last beat of the record lack one RR neighbour
        feats = feats.iloc[1:-1].reset_index(drop=True)
        feats["record"] = record
        feats["sample_det"] = sample_det[idx][1:-1]
        feats["ann_sample"] = npz["ann_sample"][idx][1:-1]
        feats["symbol"] = npz["symbol"][idx][1:-1].astype(str)
        feats["aami"] = npz["aami"][idx][1:-1].astype(str)
        feats["split"] = npz["split"][idx][1:-1].astype(str)
        frames.append(feats)

    features = pd.concat(frames, ignore_index=True)
    features["sample_det"] = features["sample_det"].astype("int64")
    features["ann_sample"] = features["ann_sample"].astype("int64")
    io.write_parquet(features, "features.parquet")
    io.mark(records=int(features["record"].nunique()), beats=len(features),
            features=FEATURES)
    log(f"s04: {len(features):,} beats, {len(FEATURES)} features, "
        f"NaN cells: {int(features[FEATURES].isna().sum().sum())}")
    return _summary(io)


def _summary(io: StageIO) -> dict:
    features = io.read_parquet("features.parquet")
    counts = features.groupby(["split", "aami"]).size().unstack(fill_value=0)
    log("s04: per-split per-class\n" + counts.to_string())
    return {"beats": len(features), "per_class": counts}


if __name__ == "__main__":
    run(load_config())
