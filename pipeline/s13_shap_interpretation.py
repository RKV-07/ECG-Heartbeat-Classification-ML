"""Stage 13 - SHAP interpretation on the test set.

Output: outputs/figures/shap_summary.png, shap_waterfall_*.png; outputs/reports/shap.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline.common import StageIO, load_config, log, path_of

MODELS = ["lgbm", "xgb", "rf"]


def top_features(shap_vals: np.ndarray, feature_names: list[str], k: int = 10) -> list[str]:
    imp = np.abs(shap_vals).mean(axis=0)
    order = np.argsort(imp)[::-1]
    return [feature_names[i] for i in order[:k]]


def run(cfg: dict) -> dict:
    io = StageIO("s13", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s13: cached, skipping")
        return {}

    import joblib
    prep = pd.read_parquet(path_of(cfg, "artifacts") / "s05" / "prepared.parquet")
    prep_json = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())
    cols = prep_json["selected_features"]

    test = prep[prep["split"] == "DS2"].reset_index(drop=True)
    X = test[cols].to_numpy(float)
    y = test["aami"].to_numpy()

    fig_dir = path_of(cfg, "outputs") / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    (path_of(cfg, "outputs") / "reports").mkdir(parents=True, exist_ok=True)

    # pick best available model (prefer lgbm)
    model = None
    model_name = None
    for name in MODELS:
        mpath = path_of(cfg, "outputs") / "models" / f"{name}.joblib"
        if mpath.exists():
            model = joblib.load(mpath)
            model_name = name
            break
    if model is None:
        log("s13: no trained model found")
        return {}

    # SHAP values
    shap_vals = None
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            shap_vals = np.mean([np.abs(s) for s in sv], axis=0)
        else:
            shap_vals = np.abs(sv)
        if shap_vals.ndim == 3:
            shap_vals = shap_vals.mean(axis=2)
    except Exception as e:
        log(f"s13: shap failed ({e}); using feature importances")
        imp = getattr(model, "feature_importances_", np.ones(len(cols)))
        shap_vals = np.tile(imp, (X.shape[0], 1))

    top = top_features(shap_vals, cols, k=min(15, len(cols)))
    io.write_json(top, "top_features.json")

    # summary bar plot
    imp = shap_vals.mean(axis=0)
    order = np.argsort(imp)[::-1][:15]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([cols[i] for i in order[::-1]], [imp[i] for i in order[::-1]])
    ax.set_xlabel("mean |SHAP|")
    fig.tight_layout()
    fig.savefig(fig_dir / "shap_summary.png")
    plt.close(fig)

    # per-class waterfall (one example each)
    for cls in sorted(pd.unique(y)):
        idx = int(np.flatnonzero(y == cls)[0]) if np.any(y == cls) else None
        if idx is None:
            continue
        fig, ax = plt.subplots(figsize=(6, 3))
        vals = shap_vals[idx]
        o = np.argsort(np.abs(vals))[::-1][:10]
        ax.barh([cols[i] for i in o[::-1]], [vals[i] for i in o[::-1]])
        ax.set_title(f"SHAP waterfall example class {cls}")
        fig.tight_layout()
        fig.savefig(fig_dir / f"shap_waterfall_{cls}.png")
        plt.close(fig)

    lines = ["# SHAP interpretation", "", f"Model: {model_name}", "",
             "Top features:", ""] + [f"- {f}" for f in top]
    io.write_text("\n".join(lines), "shap.md")
    (path_of(cfg, "outputs") / "reports" / "shap.md").write_text("\n".join(lines), encoding="utf-8")
    (path_of(cfg, "outputs") / "reports").mkdir(parents=True, exist_ok=True)
    log("s13: shap interpretation complete")
    return {"model": model_name, "top": top}


if __name__ == "__main__":
    run(load_config())
