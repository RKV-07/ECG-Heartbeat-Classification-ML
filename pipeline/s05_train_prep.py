"""Stage 05 - train prep: fit-on-train scaler, variance filter, correlation prune.

Output: artifacts/s05/prepared.parquet, scaler.joblib, prep.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from pipeline.common import StageIO, load_config, log

FEATURES = [
    "rr_prev", "rr_next", "rr_ratio", "qrs_width", "r_amp", "p2p",
    "max_upslope", "max_downslope", "energy", "zcr", "mean_amp", "std_amp",
    "skewness", "kurtosis", "qrs_area", "t_amp", "pre_mean", "rel_r_amp",
    "crest", "diff_energy",
]

# Locked by data validation (check 8 + 10).
DROPPED_VARIANCE = ["zcr"]
DROPPED_CORR = ["diff_energy", "max_downslope", "mean_amp", "r_amp", "skewness", "std_amp"]
# structural leakage: unavailable at beat-time inference (plan pass-2).
DROPPED_LEAKAGE = ["rr_next"]
IDENTITY_COLS = ["record", "sample_det", "ann_sample", "symbol", "aami", "split"]


def selected_features() -> list[str]:
    drop = set(DROPPED_VARIANCE) | set(DROPPED_CORR) | set(DROPPED_LEAKAGE)
    return [f for f in FEATURES if f not in drop]


def fit_scaler(train_df: pd.DataFrame, cols: list[str]) -> StandardScaler:
    sc = StandardScaler()
    sc.fit(train_df[cols].to_numpy(dtype=float))
    return sc


def transform(df: pd.DataFrame, sc: StandardScaler, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    out[cols] = sc.transform(df[cols].to_numpy(dtype=float))
    return out


def class_weights(labels: pd.Series) -> dict[str, float]:
    counts = labels.value_counts()
    n = len(labels)
    k = len(counts)
    return {str(c): float(n / (k * cnt)) for c, cnt in counts.items()}


def run(cfg: dict) -> dict:
    io = StageIO("s05", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s05: cached, skipping")
        return {"features": selected_features()}

    feats = pd.read_parquet(Path(cfg["paths"]["artifacts"]) / "s04" / "features.parquet")
    # Option 3: fold Q (unlearnable, 8 train / 7 test) and S (944 train, 4% recall)
    # into N for the deployed 3-class model (N/V/F). AAMI 5-class comparability is
    # preserved in the s01 split table and the s02b detector benchmark.
    feats = feats.copy()
    feats.loc[feats["aami"].isin(["Q", "S"]), "aami"] = "N"
    train = feats[feats["split"] == "DS1"]
    # det_score (FrFT magnitude at R) was measured in Phase 2 and HURT DS2
    # balanced accuracy by ~0.08 (controlled A/B, 2026-12-02); kept out.
    cols = selected_features()
    sc = fit_scaler(train, cols)

    prepared = transform(feats, sc, cols)
    # keep identity + selected scaled features
    keep = IDENTITY_COLS + cols
    prepared = prepared[keep]

    io.write_parquet(prepared, "prepared.parquet")
    joblib.dump(sc, io.path("scaler.joblib"))
    io.write_json(
        {
            "selected_features": cols,
            "dropped_variance": DROPPED_VARIANCE,
            "dropped_corr": DROPPED_CORR,
            "dropped_leakage": DROPPED_LEAKAGE,
            "class_weights": class_weights(train["aami"]),
            "n_train": int(len(train)),
            "n_test": int((feats["split"] == "DS2").sum()),
        },
        "prep.json",
    )
    log(f"s05: {len(prepared):,} beats, {len(cols)} features kept")
    return {"beats": len(prepared), "features": len(cols)}


if __name__ == "__main__":
    run(load_config())
