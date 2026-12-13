"""Stage 06 - grouped CV training (LGBM / XGB / RF).

Output: artifacts/s06/cv_results.parquet, best_params.json; outputs/models/*.joblib
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score

from pipeline.common import StageIO, load_config, log, path_of

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover
    LGBMClassifier = None
try:
    from pipeline.xgb_wrapper import XGBStringLabel as XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None

MODELS = ["lgbm", "xgb", "rf"]
N_SPLITS = 5
N_ITER = 8
SEED = 42


def make_cv_splits(groups, y, n_splits=N_SPLITS, seed=SEED):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def metric_dict(y_true, y_pred) -> dict:
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def build_estimator(name: str, seed: int = SEED):
    if name == "lgbm":
        if LGBMClassifier is None:
            raise RuntimeError("lightgbm not installed")
        return LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1)
    if name == "xgb":
        if XGBClassifier is None:
            raise RuntimeError("xgboost not installed")
        return XGBClassifier(random_state=seed, eval_metric="mlogloss",
                            n_jobs=1, verbosity=0)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=1)
    raise ValueError(name)


def param_grid(name: str) -> dict:
    if name == "lgbm":
        return {"n_estimators": [100, 300], "learning_rate": [0.05, 0.1],
                "num_leaves": [31, 63], "max_depth": [-1, 6]}
    if name == "xgb":
        return {"n_estimators": [100, 300], "learning_rate": [0.05, 0.1],
                "max_depth": [3, 6], "subsample": [0.8, 1.0]}
    if name == "rf":
        return {"n_estimators": [100, 300], "max_depth": [None, 10],
                "min_samples_leaf": [1, 3]}
    raise ValueError(name)


def oversample_minority(df: pd.DataFrame, target: int = 5000, k: int = 5,
                        seed: int = SEED, only: tuple[str, ...] = ("F",)) -> pd.DataFrame:
    """k-NN SMOTE on the listed minority classes only (default: F).

    S and Q are folded into N upstream (s05), so only F is scarce here.
    Restricting avoids re-inflating V (2.9k) or N.
    """
    rng = np.random.default_rng(seed)
    counts = df["aami"].value_counts()
    majority = int(counts.max())
    target = min(target, majority)
    frames = [df]
    for cls, cnt in counts.items():
        if cls not in only or cnt >= target:
            continue
        sub = df[df["aami"] == cls].reset_index(drop=True)
        if len(sub) < 2:
            continue
        # k nearest neighbors within the same class (feature space)
        from sklearn.neighbors import NearestNeighbors
        # use the prepared feature columns available
        feat_cols = [c for c in sub.columns if c not in
                     ("record", "sample_det", "ann_sample", "symbol", "aami", "split")]
        Xf = sub[feat_cols].to_numpy(dtype=float)
        k_eff = min(k, len(sub) - 1)
        nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(Xf)
        idxs = nn.kneighbors(Xf, return_distance=False)[:, 1:]
        need = target - len(sub)
        synth_rows = []
        for _ in range(need):
            i = int(rng.integers(0, len(sub)))
            nbr = int(rng.choice(idxs[i]))
            lam = float(rng.random())
            row = sub.iloc[i].copy()
            for col in feat_cols:
                row[col] = sub.iloc[i][col] + lam * (sub.iloc[nbr][col] - sub.iloc[i][col])
            # keep identity from source sample
            row["record"] = sub.iloc[i]["record"]
            row["aami"] = cls
            row["split"] = sub.iloc[i]["split"]
            synth_rows.append(row)
        if synth_rows:
            frames.append(pd.DataFrame(synth_rows))
    out = pd.concat(frames, ignore_index=True)
    return out

def run(cfg: dict) -> dict:
    io = StageIO("s06", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s06: cached, skipping")
        return {"models": MODELS}

    prep = pd.read_parquet(path_of(cfg, "artifacts") / "s05" / "prepared.parquet")
    prep_json = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())
    cols = prep_json["selected_features"]
    train = prep[prep["split"] == "DS1"].reset_index(drop=True)
    train = oversample_minority(train, target=5000, seed=cfg.get("seed", 42))
    log(f"s06: oversampled DS1 -> {len(train):,} beats "
        f"({train['aami'].value_counts().to_dict()})")
    X = train[cols].to_numpy(dtype=float)
    y = train["aami"].to_numpy()
    groups = train["record"].astype(str).to_numpy()
    cw = {str(c): float(len(y) / (len(np.unique(y)) * (y == c).sum()))
          for c in np.unique(y)}
    sample_weight = np.asarray([cw[str(v)] for v in y], dtype=float)

    rows = []
    out_dir = path_of(cfg, "outputs") / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        est = build_estimator(name)
        grid = param_grid(name)
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        search = RandomizedSearchCV(est, grid, n_iter=N_ITER, cv=cv,
                                   scoring="balanced_accuracy", n_jobs=1,
                                   random_state=SEED, refit=True)
        search.fit(X, y, groups=groups, sample_weight=sample_weight)
        best = search.best_estimator_
        joblib.dump(best, out_dir / f"{name}.joblib")
        # isotonic calibration on out-of-fold probabilities (same grouped splits,
        # same sample_weight as the search so OOF matches the final model's scale)
        from sklearn.isotonic import IsotonicRegression
        from sklearn.model_selection import cross_val_predict
        oof = cross_val_predict(best, X, y, cv=cv, groups=groups,
                                method="predict_proba", n_jobs=1,
                                params={"sample_weight": sample_weight})
        cal_classes = list(np.unique(y))
        # cross_val_predict columns follow np.unique(y) order == model.classes_
        iso = []
        for i, c in enumerate(cal_classes):
            reg = IsotonicRegression(out_of_bounds="clip")
            reg.fit(oof[:, i], (y == c).astype(float))
            iso.append(reg)
        joblib.dump({"classes": cal_classes, "calibrators": iso},
                    io.path(f"isotonic_{name}.joblib"))
        rows.append({
            "model": name,
            "best_params": json.dumps(search.best_params_, default=str),
            "cv_balanced_accuracy": float(search.best_score_),
            "cv_macro_f1": float(np.mean(search.cv_results_["mean_test_score"])),
        })
        log(f"s06: {name} best balanced_acc={search.best_score_:.4f}")

    cv_df = pd.DataFrame(rows)
    io.write_parquet(cv_df, "cv_results.parquet")
    io.write_json({r["model"]: json.loads(r["best_params"]) for r in rows}, "best_params.json")
    io.mark(models=MODELS)
    log(f"s06: trained {len(MODELS)} models")
    return {"models": MODELS}


if __name__ == "__main__":
    run(load_config())
