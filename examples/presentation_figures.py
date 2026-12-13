"""Generate presentation figures: confusion matrices, metric bars, per-class P/R,
ROC curves, and HD regenerations of robustness/SHAP summary.

Output: outputs/figures/presentation/*.png (9 files, nothing else touched).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_curve)
from sklearn.preprocessing import label_binarize

from pipeline.common import load_config, log, path_of
from pipeline.s08_eval import metric_block

MODELS = ["lgbm", "xgb", "rf"]
DISPLAY = {"lgbm": "LightGBM", "xgb": "XGBoost", "rf": "Random Forest"}
COLORS = {"lgbm": "#0072B2", "xgb": "#D55E00", "rf": "#009E73"}
CLASSES = ["F", "N", "V"]
EXPECT = {
    "confusion_matrices.png": (3000, 920),
    "cm_lgbm.png": (920, 800),
    "cm_xgb.png": (920, 800),
    "cm_rf.png": (920, 800),
    "metrics_bars.png": (2400, 1000),
    "per_class_precision_recall.png": (2200, 900),
    "roc_curves.png": (1400, 1100),
    "robustness_hd.png": (1600, 1000),
    "shap_summary_hd.png": (1600, 1000),
}


def load_ds2(cfg):
    prep = pd.read_parquet(path_of(cfg, "artifacts") / "s05" / "prepared.parquet")
    cols = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())["selected_features"]
    test = prep[prep["split"] == "DS2"].reset_index(drop=True)
    return test[cols].to_numpy(float), test["aami"].to_numpy(), cols


def predict_all(cfg, X):
    out = {}
    for name in MODELS:
        model = joblib.load(path_of(cfg, "outputs") / "models" / f"{name}.joblib")
        out[name] = {"model": model, "proba": model.predict_proba(X), "pred": model.predict(X)}
    return out


def cm_panel(ax, counts, title):
    cm = counts / counts.sum(axis=1, keepdims=True)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            v, c = cm[i, j], counts[i, j]
            ax.text(j, i, f"{c}\n{v:.1%}", ha="center", va="center",
                    color="white" if v > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)


def fig_confusions(cfg, y, preds, out_dir):
    # combined 1x3
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, name in zip(axes, MODELS):
        counts = confusion_matrix(y, preds[name]["pred"], labels=CLASSES)
        cm_panel(ax, counts, f"{DISPLAY[name]}")
    fig.suptitle("Row-normalized confusion matrices (DS2, n=45,991)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=200)
    plt.close(fig)
    # single-model versions
    for name in MODELS:
        fig, ax = plt.subplots(figsize=(4.6, 4))
        counts = confusion_matrix(y, preds[name]["pred"], labels=CLASSES)
        cm_panel(ax, counts, f"{DISPLAY[name]} (DS2)")
        fig.tight_layout()
        fig.savefig(out_dir / f"cm_{name}.png", dpi=200)
        plt.close(fig)


def fig_metrics(y, preds, eval_df, out_dir):
    rows = {}
    for name in MODELS:
        p, pb = preds[name]["pred"], preds[name]["proba"]
        mb = metric_block(y, p, pb, CLASSES)
        rows[name] = [
            accuracy_score(y, p),
            precision_score(y, p, average="macro", zero_division=0),
            recall_score(y, p, average="macro", zero_division=0),
            mb["specificity_macro"],
            f1_score(y, p, average="macro", zero_division=0),
            mb["roc_auc_ovr_macro"],
            mb["pr_auc_macro"],
        ]
        ref = eval_df[eval_df["model"] == name].iloc[0]
        assert np.allclose(rows[name][3:], [ref["specificity_macro"], ref["macro_f1"],
                                            ref["roc_auc_ovr_macro"], ref["pr_auc_macro"]]), name
    labels = ["Accuracy", "Precision\n(macro)", "Recall\n(macro)", "Specificity\n(macro)",
              "F1\n(macro)", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12, 5))
    for k, name in enumerate(MODELS):
        pos = x + (k - 1) * w
        bars = ax.bar(pos, rows[name], w, label=DISPLAY[name], color=COLORS[name])
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score")
    ax.set_title("Final test-set metrics by model (DS2, 12 features, argmax)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.30)
    fig.text(0.06, 0.04, "Recall (macro) = balanced accuracy in single-label multiclass.",
             fontsize=9, style="italic")
    fig.savefig(out_dir / "metrics_bars.png", dpi=200)
    plt.close(fig)


def fig_per_class(y, preds, out_dir):
    prec = {n: precision_score(y, preds[n]["pred"], labels=CLASSES,
                               average=None, zero_division=0) for n in MODELS}
    rec = {n: recall_score(y, preds[n]["pred"], labels=CLASSES,
                           average=None, zero_division=0) for n in MODELS}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, data, title in zip(axes, [prec, rec], ["Precision", "Recall"]):
        x = np.arange(len(CLASSES))
        w = 0.25
        for k, name in enumerate(MODELS):
            bars = ax.bar(x + (k - 1) * w, data[name], w,
                          label=DISPLAY[name], color=COLORS[name])
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
        ax.set_xticks(x, CLASSES)
        ax.set_ylim(0, 1.08)
        ax.set_title(f"{title} by class (DS2)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "per_class_precision_recall.png", dpi=200)
    plt.close(fig)


def fig_roc(y, preds, out_dir):
    yb = label_binarize(y, classes=CLASSES)
    grid = np.linspace(0, 1, 1001)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name in MODELS:
        pb = preds[name]["proba"]
        mean_tpr = np.zeros_like(grid)
        for i in range(len(CLASSES)):
            fpr, tpr, _ = roc_curve(yb[:, i], pb[:, i])
            mean_tpr += np.interp(grid, fpr, tpr)
        mean_tpr /= len(CLASSES)
        auc = np.trapezoid(mean_tpr, grid)
        ax.plot(grid, mean_tpr, color=COLORS[name], lw=2,
                label=f"{DISPLAY[name]} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Macro-averaged one-vs-rest ROC (DS2)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png", dpi=200)
    plt.close(fig)


def fig_robustness_hd(cfg, out_dir):
    df = pd.read_parquet(path_of(cfg, "artifacts") / "s11" / "robustness.parquet")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["snr_db"], df["balanced_accuracy"], marker="o", lw=2,
            color=COLORS["lgbm"], label="balanced accuracy")
    ax.plot(df["snr_db"], df["macro_f1"], marker="s", lw=2,
            color=COLORS["xgb"], label="macro-F1")
    for xi, yi in zip(df["snr_db"], df["balanced_accuracy"]):
        ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=COLORS["lgbm"])
    for xi, yi in zip(df["snr_db"], df["macro_f1"]):
        ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=8, color=COLORS["xgb"])
    ax.set_xlabel("AWGN SNR (dB)")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1)
    ax.set_title("LightGBM robustness to additive white Gaussian noise (DS2)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "robustness_hd.png", dpi=200)
    plt.close(fig)


def fig_shap_hd(cfg, X, cols, out_dir):
    model = joblib.load(path_of(cfg, "outputs") / "models" / "lgbm.joblib")
    import shap
    sv = shap.TreeExplainer(model).shap_values(X)
    if isinstance(sv, list):
        vals = np.mean([np.abs(s) for s in sv], axis=0)
    else:
        vals = np.abs(sv)
    if vals.ndim == 3:
        vals = vals.mean(axis=2)
    imp = vals.mean(axis=0)
    order = np.argsort(imp)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([cols[i] for i in order[::-1]], [imp[i] for i in order[::-1]],
            color=COLORS["lgbm"])
    ax.set_xlabel("mean |SHAP|")
    ax.set_title("LightGBM mean |SHAP| (DS2, 12 features)")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_summary_hd.png", dpi=200)
    plt.close(fig)


def main():
    cfg = load_config()
    out_dir = path_of(cfg, "outputs") / "figures" / "presentation"
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y, cols = load_ds2(cfg)
    preds = predict_all(cfg, X)
    eval_df = pd.read_parquet(path_of(cfg, "artifacts") / "s08" / "eval_results.parquet")

    fig_confusions(cfg, y, preds, out_dir)
    fig_metrics(y, preds, eval_df, out_dir)
    fig_per_class(y, preds, out_dir)
    fig_roc(y, preds, out_dir)
    fig_robustness_hd(cfg, out_dir)
    fig_shap_hd(cfg, X, cols, out_dir)

    # size assertions (2)
    for fname, (ew, eh) in EXPECT.items():
        w, h = Image.open(out_dir / fname).size
        assert (w, h) == (ew, eh), f"{fname}: {w}x{h} != {ew}x{eh}"
        log(f"presentation: {fname} {w}x{h} ok")
    log(f"presentation: all {len(EXPECT)} figures written to {out_dir}")


if __name__ == "__main__":
    main()
