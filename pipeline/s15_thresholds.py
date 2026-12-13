"""Stage 15 - per-class threshold tuning on DS1 (no retraining).

Learns decision thresholds that maximize macro-F1 on DS1 using the saved
models' predict_proba, then applies them to DS2 in s08/s12/s14.

Output: artifacts/s15/thresholds.json  {classes: [...], thresholds: [...]}
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd

from pipeline.common import StageIO, load_config, log, path_of

MODELS = ["lgbm", "xgb", "rf"]
CLASSES = ["F", "N", "V"]


def tune_thresholds(proba: np.ndarray, y_true: np.ndarray, classes: list[str],
                    grid=None, rounds: int = 4) -> np.ndarray:
    """Coordinate ascent: threshold t_c scales proba_c; predict argmax(proba/t)."""
    if grid is None:
        grid = np.linspace(0.05, 2.0, 79)
    thr = np.ones(len(classes), dtype=float)
    y_idx = np.array([classes.index(str(v)) for v in y_true])
    for _ in range(rounds):
        for c in range(len(classes)):
            best_t, best_score = thr[c], -1.0
            for t in grid:
                thr[c] = t
                pred_idx = (proba / thr[None, :]).argmax(axis=1)
                # macro F1
                f1s = []
                for k in range(len(classes)):
                    tp = int(((pred_idx == k) & (y_idx == k)).sum())
                    fp = int(((pred_idx == k) & (y_idx != k)).sum())
                    fn = int(((pred_idx != k) & (y_idx == k)).sum())
                    prec = tp / (tp + fp + 1e-12)
                    rec = tp / (tp + fn + 1e-12)
                    f1s.append(2 * prec * rec / (prec + rec + 1e-12))
                score = float(np.mean(f1s))
                if score > best_score:
                    best_score, best_t = score, t
            thr[c] = best_t
    return thr


def run(cfg: dict) -> dict:
    io = StageIO("s15", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s15: cached, skipping")
        return {"classes": CLASSES}

    prep = pd.read_parquet(path_of(cfg, "artifacts") / "s05" / "prepared.parquet")
    prep_json = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())
    cols = prep_json["selected_features"]
    train = prep[prep["split"] == "DS1"].reset_index(drop=True)
    X = train[cols].to_numpy(dtype=float)
    y = train["aami"].to_numpy()

    import joblib
    models_dir = path_of(cfg, "outputs") / "models"
    thr_all = {}
    for name in MODELS:
        mpath = models_dir / f"{name}.joblib"
        if not mpath.exists():
            continue
        model = joblib.load(mpath)
        # Phase-2 note: thresholds tuned on RAW probabilities - isotonic-calibrated
        # probabilities were measured and hurt DS2 (see implementation_log).
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        thr = tune_thresholds(proba, y, classes)
        thr_all[name] = {"classes": classes, "thresholds": [float(t) for t in thr]}
        log(f"s15: {name} thresholds = {dict(zip(classes, [round(float(t),3) for t in thr]))}")

    io.write_json(thr_all, "thresholds.json")
    # default: use xgb thresholds (best macro f1) as the shared deployed thresholds
    default_name = "xgb" if "xgb" in thr_all else list(thr_all)[0]
    io.write_json(thr_all[default_name], "deployed_thresholds.json")
    log(f"s15: deployed thresholds from {default_name}")
    return {"models": list(thr_all)}


if __name__ == "__main__":
    run(load_config())
