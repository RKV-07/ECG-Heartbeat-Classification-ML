"""Stage 12 - error analysis: misclassified beats, slices, failure modes.

Output: artifacts/s12/errors.parquet; outputs/reports/error_analysis.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import pandas as pd

from pipeline.common import (StageIO, load_config, log, path_of,
                             apply_thresholds)

MODELS = ["lgbm", "xgb", "rf"]


def error_rate(n_wrong: int, n_total: int) -> float:
    if n_total <= 0:
        return 0.0
    return float(n_wrong / n_total)


def confusion_slices(df: pd.DataFrame, true_col: str = "true", pred_col: str = "pred") -> pd.DataFrame:
    return (df.groupby([true_col, pred_col]).size().reset_index(name="count"))


def run(cfg: dict) -> dict:
    io = StageIO("s12", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s12: cached, skipping")
        return {}

    import joblib
    prep = pd.read_parquet(path_of(cfg, "artifacts") / "s05" / "prepared.parquet")
    prep_json = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())
    cols = prep_json["selected_features"]

    test = prep[prep["split"] == "DS2"].reset_index(drop=True)
    X = test[cols].to_numpy(float)
    y = test["aami"].to_numpy()

    frames = []
    for name in MODELS:
        mpath = path_of(cfg, "outputs") / "models" / f"{name}.joblib"
        if not mpath.exists():
            continue
        model = joblib.load(mpath)
        proba = model.predict_proba(X)
        # raw argmax, same deployment rule as s08 (see s08 Phase-2 verdict)
        pred = apply_thresholds(proba, list(model.classes_), None)
        err = test.copy()
        err["model"] = name
        err["pred"] = pred
        err["wrong"] = (pred != y)
        frames.append(err[["record", "sample_det", "aami", "model", "pred", "wrong"]].rename(
            columns={"aami": "true"}))

    if not frames:
        log("s12: no models available")
        return {}
    errors = pd.concat(frames, ignore_index=True)
    io.write_parquet(errors, "errors.parquet")

    # per-record error rates
    per_rec_rows = []
    for (m, rec), d in errors.groupby(["model", "record"]):
        per_rec_rows.append({
            "model": m, "record": rec, "n": len(d),
            "wrong": int(d["wrong"].sum()),
            "error_rate": error_rate(int(d["wrong"].sum()), len(d)),
        })
    per_rec = pd.DataFrame(per_rec_rows)
    io.write_parquet(per_rec, "per_record_errors.parquet")

    # report
    lines = ["# Error analysis", ""]
    for name in MODELS:
        sub = errors[errors["model"] == name]
        if sub.empty:
            continue
        n_wrong = int(sub["wrong"].sum())
        lines.append(f"## {name}: {n_wrong}/{len(sub)} wrong ({100*n_wrong/len(sub):.2f}%)")
        sl = confusion_slices(sub)
        lines.append(sl.to_string(index=False))
        lines.append("")
    (path_of(cfg, "outputs") / "reports").mkdir(parents=True, exist_ok=True)
    (path_of(cfg, "outputs") / "reports" / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    io.write_text("\n".join(lines), "error_analysis.md")
    log("s12: error analysis complete")
    return {"models": MODELS}


if __name__ == "__main__":
    run(load_config())
