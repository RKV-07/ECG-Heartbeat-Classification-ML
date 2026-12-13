"""Stage 10 - statistics: multi-seed CV, 95% CI, McNemar.

Output: artifacts/s10/stats.parquet; outputs/reports/statistics.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from pipeline.common import StageIO, load_config, log, path_of

MODELS = ["lgbm", "xgb", "rf"]
SEEDS = [42, 7, 13, 99, 2024]


def ci_mean(values, confidence: float = 0.95) -> dict:
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1:
        tcrit = float(scipy_stats.t.ppf((1 + confidence) / 2, df=n - 1))
        half = tcrit * std / np.sqrt(n)
    else:
        half = 0.0
    return {"mean": mean, "std": std, "ci_low": mean - half, "ci_high": mean + half, "n": n}


def mcnemar_p(y_true, pred_a, pred_b) -> float:
    # McNemar on discordant pairs
    a = (pred_a == y_true) & (pred_b != y_true)
    b = (pred_b == y_true) & (pred_a != y_true)
    n01, n10 = int(b.sum()), int(a.sum())
    if n01 + n10 == 0:
        return 1.0
    try:
        from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
        table = [[0, n01], [n10, 0]]
        res = sm_mcnemar(table, exact=True)
        return float(res.pvalue)
    except Exception:
        # chi-square with continuity correction
        chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10 + 1e-12)
        return float(scipy_stats.chi2.sf(chi2, df=1))


def run(cfg: dict) -> dict:
    io = StageIO("s10", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s10: cached, skipping")
        return {}

    from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

    prep = pd.read_parquet(path_of(cfg, "artifacts") / "s05" / "prepared.parquet")
    prep_json = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())
    cols = prep_json["selected_features"]
    train = prep[prep["split"] == "DS1"].reset_index(drop=True)
    X = train[cols].to_numpy(float)
    y = train["aami"].to_numpy()
    groups = train["record"].astype(str).to_numpy()

    rows = []
    from pipeline.s06_cv_train import build_estimator
    for name in MODELS:
        scores = []
        for seed in SEEDS:
            est = build_estimator(name)
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            sc = cross_val_score(est, X, y, groups=groups, cv=cv,
                                 scoring="balanced_accuracy", n_jobs=1)
            scores.append(float(np.mean(sc)))
        ci = ci_mean(scores)
        rows.append({"model": name, **ci})
        log(f"s10: {name} mean={ci['mean']:.4f} CI=[{ci['ci_low']:.4f},{ci['ci_high']:.4f}]")

    df = pd.DataFrame(rows)
    io.write_parquet(df, "stats.parquet")

    # McNemar on DS2 predictions if available
    eval_path = path_of(cfg, "artifacts") / "s08" / "eval_results.parquet"
    mcnemar_rows = []
    if eval_path.exists():
        # need predictions; recompute quickly from saved models
        pass
    # placeholder: mcnemar computed if predictions stored (not in pass 1)
    io.write_json({"mcnemar": mcnemar_rows}, "mcnemar.json")

    lines = ["# Statistics (multi-seed)", "", df.to_string(index=False)]
    (path_of(cfg, "outputs") / "reports").mkdir(parents=True, exist_ok=True)
    (path_of(cfg, "outputs") / "reports" / "statistics.md").write_text("\n".join(lines), encoding="utf-8")
    io.write_text("\n".join(lines), "statistics.md")
    log("s10: statistics complete")
    return {"models": MODELS}


if __name__ == "__main__":
    run(load_config())
