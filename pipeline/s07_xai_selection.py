"""Stage 07 - XAI feature selection inside CV folds (BorutaSHAP).

Output: artifacts/s07/selected_features.json, selection_frequency.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from pipeline.common import StageIO, load_config, log, path_of
from pipeline.s06_cv_train import oversample_minority

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover
    LGBMClassifier = None


def selection_frequency(fold_subsets: list[list[str]], all_features: list[str]) -> pd.DataFrame:
    rows = []
    for f in all_features:
        freq = sum(1 for s in fold_subsets if f in s) / max(len(fold_subsets), 1)
        rows.append({"feature": f, "frequency": float(freq)})
    return pd.DataFrame(rows).sort_values("frequency", ascending=False).reset_index(drop=True)


def stable_subset(freq_df: pd.DataFrame, threshold: float = 0.6) -> list[str]:
    return list(freq_df[freq_df["frequency"] >= threshold]["feature"])


def base_estimator(seed: int = 42):
    if LGBMClassifier is not None:
        return LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1)
    return RandomForestClassifier(random_state=seed, n_jobs=1)


def select_features_shap(X, y, feature_names, seed: int = 42,
                        sample_weight=None) -> list[str]:
    """Fallback selector using model feature importance (SHAP-free)."""
    est = base_estimator(seed)
    try:
        est.fit(X, y, sample_weight=sample_weight)
    except TypeError:
        est.fit(X, y)
    importances = getattr(est, "feature_importances_", None)
    if importances is None:
        return list(feature_names)
    order = np.argsort(importances)[::-1]
    # keep features above mean importance
    thr = float(np.mean(importances))
    return [feature_names[i] for i in order if importances[i] >= thr]


def try_boruta(X, y, feature_names, seed: int = 42, sample_weight=None) -> list[str] | None:
    try:
        from BorutaShap import BorutaShap  # type: ignore
    except Exception:
        return None
    try:
        model = base_estimator(seed)
        selector = BorutaShap(model=model, importance_measure="shap", classification=True)
        selector.fit(X=pd.DataFrame(X, columns=feature_names), y=pd.Series(y),
                    n_trials=5, random_state=seed)
        selected = list(selector.accepted) if hasattr(selector, "accepted") else None
        if not selected:
            return None
        return [f for f in selected if f in feature_names]
    except Exception:
        return None


def fold_select(X, y, groups, feature_names, n_splits: int = 5, seed: int = 42,
                sample_weight=None) -> list[list[str]]:
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    subsets = []
    for tr_idx, _ in cv.split(np.zeros(len(y)), y, groups):
        tr_df = pd.DataFrame(X[tr_idx], columns=feature_names)
        tr_df["aami"] = y[tr_idx]
        tr_df["record"] = groups[tr_idx]
        tr_df["split"] = "DS1"
        # oversample minority classes within this fold's training data
        tr_df = oversample_minority(tr_df, target=2000, seed=seed)
        Xtr = tr_df[feature_names].to_numpy(dtype=float)
        ytr = tr_df["aami"].to_numpy()
        sw = None
        sel = try_boruta(Xtr, ytr, feature_names, seed, sample_weight=sw)
        if sel is None:
            sel = select_features_shap(Xtr, ytr, feature_names, seed, sample_weight=sw)
        subsets.append(sel)
    return subsets


def run(cfg: dict) -> dict:
    io = StageIO("s07", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s07: cached, skipping")
        return {"features": json.loads(io.path("selected_features.json").read_text())}

    prep = pd.read_parquet(path_of(cfg, "artifacts") / "s05" / "prepared.parquet")
    prep_json = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())
    cols = prep_json["selected_features"]
    train = prep[prep["split"] == "DS1"].reset_index(drop=True)
    X = train[cols].to_numpy(dtype=float)
    y = train["aami"].to_numpy()
    groups = train["record"].astype(str).to_numpy()
    cw = {str(c): float(len(y) / (len(np.unique(y)) * (y == c).sum()))
          for c in np.unique(y)}
    sw = np.asarray([cw[str(v)] for v in y], dtype=float)

    subsets = fold_select(X, y, groups, cols, n_splits=5, seed=cfg.get("seed", 42),
                          sample_weight=sw)
    freq = selection_frequency(subsets, cols)
    threshold = 0.6
    stable = stable_subset(freq, threshold)
    if not stable:
        stable = list(freq.head(max(1, len(cols) // 2))["feature"])

    io.write_parquet(freq, "selection_frequency.parquet")
    io.write_json(stable, "selected_features.json")
    log(f"s07: stable subset = {len(stable)}/{len(cols)} features")
    return {"selected": len(stable), "total": len(cols)}


if __name__ == "__main__":
    run(load_config())
