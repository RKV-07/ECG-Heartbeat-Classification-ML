"""Stage 09 - ablation: feature subset (all vs SHAP-selected).

Output: artifacts/s09/ablation.parquet; outputs/reports/ablation.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from pipeline.common import StageIO, load_config, log, path_of

MODELS = ["lgbm", "xgb", "rf"]


def ablation_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def make_ablation_rows(model_name: str, all_score: float, sel_score: float,
                      n_all: int, n_sel: int) -> list[dict]:
    return [
        {"model": model_name, "variant": "all_features", "balanced_accuracy": float(all_score),
         "n_features": int(n_all)},
        {"model": model_name, "variant": "shap_selected", "balanced_accuracy": float(sel_score),
         "n_features": int(n_sel)},
    ]


def _cv_score(est, X, y, groups, seed=42):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_score(est, X, y, groups=groups, cv=cv, scoring="balanced_accuracy", n_jobs=1)
    return float(np.mean(scores))


def run(cfg: dict) -> dict:
    io = StageIO("s09", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s09: cached, skipping")
        return {}

    import joblib
    prep = pd.read_parquet(path_of(cfg, "artifacts") / "s05" / "prepared.parquet")
    prep_json = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())
    all_cols = prep_json["selected_features"]
    sel_path = path_of(cfg, "artifacts") / "s07" / "selected_features.json"
    sel_cols = json.loads(sel_path.read_text()) if sel_path.exists() else all_cols
    if not sel_cols:
        sel_cols = all_cols

    train = prep[prep["split"] == "DS1"].reset_index(drop=True)
    y = train["aami"].to_numpy()
    groups = train["record"].astype(str).to_numpy()

    rows = []
    models_dir = path_of(cfg, "outputs") / "models"
    for name in MODELS:
        try:
            joblib.load(models_dir / f"{name}.joblib")
        except Exception:
            from pipeline.s06_cv_train import build_estimator
        from pipeline.s06_cv_train import build_estimator
        # use default estimator for ablation CV (fast)
        est = build_estimator(name)
        all_score = _cv_score(est, train[all_cols].to_numpy(float), y, groups)
        sel_score = _cv_score(est, train[sel_cols].to_numpy(float), y, groups)
        rows.extend(make_ablation_rows(name, all_score, sel_score, len(all_cols), len(sel_cols)))
        log(f"s09: {name} all={all_score:.4f} sel={sel_score:.4f}")

    df = ablation_table(rows)
    io.write_parquet(df, "ablation.parquet")
    # markdown report
    lines = ["# Ablation (feature subset)", "", df.to_string(index=False)]
    io.write_text("\n".join(lines), "ablation.md")
    # also copy to outputs/reports
    (path_of(cfg, "outputs") / "reports").mkdir(parents=True, exist_ok=True)
    (path_of(cfg, "outputs") / "reports" / "ablation.md").write_text("\n".join(lines), encoding="utf-8")
    log("s09: ablation complete")
    return {"rows": len(rows)}


if __name__ == "__main__":
    run(load_config())
