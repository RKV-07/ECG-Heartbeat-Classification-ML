"""Stage 14 - deliverables: model card, inference demo, results tables.

Output: outputs/reports/model_card.md; outputs/demo/inference.py; paper/tables/*.tex
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import pandas as pd

from pipeline.common import StageIO, load_config, log, path_of

MODELS = ["lgbm", "xgb", "rf"]


def model_card_text(metrics_df: pd.DataFrame | None, n_features: int, n_beats: int) -> str:
    lines = [
        "# Model Card - ECG Arrhythmia Classifier",
        "",
        "## Intended use",
        "Research prototype for 3-class heartbeat classification (N/V/F, S and Q "
        "folded into N) on MIT-BIH. Not for clinical diagnosis.",
        "",
        "## Data",
        f"- MIT-BIH Arrhythmia Database, {n_beats} beats after paced exclusion.",
        "- Patient-disjoint DS1/DS2 split (de Chazal 2004).",
        "",
        "## Features",
        f"- {n_features} hand-crafted features (temporal, morphological, statistical).",
        "- Scaler fit on DS1 only; `rr_next` excluded from deployed set (leakage).",
        "",
        "## Models",
        "- LightGBM, XGBoost, Random Forest (SVM dropped).",
        "",
        "## Metrics (DS2)",
    ]
    if metrics_df is not None and not metrics_df.empty:
        lines.append(metrics_df.to_string(index=False))
    else:
        lines.append("Pending (run stages 05-08).")
    lines += [
        "",
        "## Limitations",
        "- Detector degrades on paced/wide-QRS records (102,104,107,217,118,228).",
        "- SVT block-merging on record 203.",
        "- Class imbalance (worst ~50.78:1); rare class F.",
        "- Research-only; not validated for clinical use.",
    ]
    return "\n".join(lines)


def inference_demo_script() -> str:
    return '''"""Single-record inference demo."""
from pathlib import Path
import sys, joblib, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.common import load_config, path_of, apply_thresholds

cfg = load_config()
features = pd.read_parquet(path_of(cfg, "artifacts") / "s04" / "features.parquet")
prep_json = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())
cols = prep_json["selected_features"]
scaler = joblib.load(path_of(cfg, "artifacts") / "s05" / "scaler.joblib")
model = joblib.load(path_of(cfg, "outputs") / "models" / "lgbm.joblib")

rec = features["record"].iloc[0]
row = features[features["record"] == rec].iloc[[0]]
X = scaler.transform(row[cols].to_numpy(float))
proba = model.predict_proba(X)[0]
# raw argmax, same deployment rule as s08
classes = list(model.classes_)
pred = model.predict(X)[0]
print("record:", rec, "pred:", pred, "proba:", dict(zip(classes, proba)))
'''


def results_table_tex(df: pd.DataFrame) -> str:
    if df is None or (isinstance(df, pd.DataFrame) and df.empty):
        return "% no results yet\\n"
    cols = list(df.columns)
    lines = ["\\begin{tabular}{" + "l" * len(cols) + "}", "\\toprule",
             " & ".join(str(c) for c in cols) + " \\\\", "\\midrule"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append(" & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\\n".join(lines) + "\\n"


def run(cfg: dict) -> dict:
    io = StageIO("s14", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s14: cached, skipping")
        return {}

    artifacts = path_of(cfg, "artifacts")
    outputs = path_of(cfg, "outputs")
    (outputs / "reports").mkdir(parents=True, exist_ok=True)
    (outputs / "demo").mkdir(parents=True, exist_ok=True)
    paper_tables = Path(cfg["paths"]["outputs"]).resolve().parent / "paper" / "tables"
    # paper/ is at repo root
    paper_tables = Path(__file__).resolve().parents[1] / "paper" / "tables"
    paper_tables.mkdir(parents=True, exist_ok=True)

    # load prepared features count
    prep = pd.read_parquet(artifacts / "s05" / "prepared.parquet")
    prep_json = json.loads((artifacts / "s05" / "prep.json").read_text())
    n_features = len(prep_json["selected_features"])

    # metrics
    metrics_df = None
    eval_path = artifacts / "s08" / "eval_results.parquet"
    if eval_path.exists():
        metrics_df = pd.read_parquet(eval_path)
        (paper_tables / "eval_results.tex").write_text(results_table_tex(metrics_df), encoding="utf-8")

    # ablation table
    abl_path = artifacts / "s09" / "ablation.parquet"
    if abl_path.exists():
        ab = pd.read_parquet(abl_path)
        (paper_tables / "ablation.tex").write_text(results_table_tex(ab), encoding="utf-8")

    card = model_card_text(metrics_df, n_features, len(prep))
    (outputs / "reports" / "model_card.md").write_text(card, encoding="utf-8")
    io.write_text(card, "model_card.md")

    demo = inference_demo_script()
    (outputs / "demo" / "inference.py").write_text(demo, encoding="utf-8")
    io.write_text(demo, "inference.py")

    log("s14: deliverables written")
    return {"tables": str(paper_tables)}


if __name__ == "__main__":
    run(load_config())
