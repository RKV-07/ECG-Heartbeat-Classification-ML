"""Stage 08 - evaluate trained models on DS2 (once).

Output: artifacts/s08/eval_results.parquet, eval_results.json; outputs/figures
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, f1_score,
                            confusion_matrix, roc_auc_score, average_precision_score)
from sklearn.preprocessing import label_binarize

from pipeline.common import StageIO, load_config, log, path_of, apply_thresholds

MODELS = ["lgbm", "xgb", "rf"]


def metric_block(y_true, y_pred, y_proba, classes) -> dict:
    cm_raw = confusion_matrix(y_true, y_pred, labels=classes)
    spec = {}
    for i, c in enumerate(classes):
        tp = float(cm_raw[i, i])
        fp = float(cm_raw[:, i].sum() - tp)
        fn = float(cm_raw[i, :].sum() - tp)
        tn = float(cm_raw.sum() - tp - fp - fn)
        spec[c] = tn / (tn + fp + 1e-12)
    # PR-AUC / ROC-AUC OvR
    Yb = label_binarize(y_true, classes=classes)
    try:
        roc = float(roc_auc_score(Yb, y_proba, multi_class="ovr", average="macro"))
    except Exception:
        roc = float("nan")
    try:
        pr = float(average_precision_score(Yb, y_proba, average="macro"))
    except Exception:
        pr = float("nan")
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "specificity_macro": float(np.mean(list(spec.values()))),
        "pr_auc_macro": pr,
        "roc_auc_ovr_macro": roc,
    }


def normalized_confusion(y_true, y_pred, classes) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=classes, normalize="true")


def run(cfg: dict) -> dict:
    io = StageIO("s08", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s08: cached, skipping")
        return {"models": MODELS}

    prep = pd.read_parquet(path_of(cfg, "artifacts") / "s05" / "prepared.parquet")
    prep_json = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())
    cols = prep_json["selected_features"]

    test = prep[prep["split"] == "DS2"].reset_index(drop=True)
    X = test[cols].to_numpy(dtype=float)
    y = test["aami"].to_numpy()
    classes = sorted(pd.unique(prep["aami"]))

    import joblib
    rows = []
    models_dir = path_of(cfg, "outputs") / "models"
    for name in MODELS:
        mpath = models_dir / f"{name}.joblib"
        if not mpath.exists():
            log(f"s08: missing model {name}, skipping")
            continue
        model = joblib.load(mpath)
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        # Phase-2 verdict (measured 2026-12-02): DS1-tuned per-class thresholds
        # raise macro-F1 (+0.02..0.05) but lower DS2 balanced accuracy
        # (RF 0.827 -> 0.597); isotonic calibration costs 0.26-0.34 ba.
        # Deploy raw argmax; both levers stay in s15 artifacts for the paper.
        pred = apply_thresholds(proba, classes, None)
        mb = metric_block(y, pred, proba, classes)
        mb["model"] = name
        mb["n_features"] = len(cols)
        rows.append(mb)
        cm = normalized_confusion(y, pred, classes)
        # save confusion matrix
        io.write_json({"classes": classes, "matrix": cm.tolist()}, f"cm_{name}.json")
        log(f"s08: {name} balanced_acc={mb['balanced_accuracy']:.4f} macro_f1={mb['macro_f1']:.4f}")

    df = pd.DataFrame(rows)
    io.write_parquet(df, "eval_results.parquet")
    io.write_json(rows, "eval_results.json")
    log(f"s08: evaluated {len(rows)} models")
    return {"models": [r["model"] for r in rows]}


if __name__ == "__main__":
    run(load_config())
