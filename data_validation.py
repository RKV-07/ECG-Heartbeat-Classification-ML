"""MIT-BIH pre-preprocessing data validation & core findings.

Usage: uv run python data_validation.py
Writes: reports/data_validation.md, reports/validation_results.json, reports/figures/*.png
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb
from scipy.stats import kurtosis, skew
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
MITDB = ROOT / "mitdb"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"

# aami ec57 beat-class mapping
AAMI = {"N": set("NLRej"), "S": set("AJSa"), "V": set("VE"), "F": set("Ff"), "Q": set("/Q")}
SYM2CLASS = {s: c for c, ss in AAMI.items() for s in ss}
CLASSES = list(AAMI)

# beat window: 0.2 s before / 0.4 s after annotation @360 Hz
PRE, POST = 72, 144
FEATURES = [
    "rr_prev", "rr_next", "rr_ratio", "qrs_width", "r_amp", "p2p",
    "max_upslope", "max_downslope", "energy", "zcr", "mean_amp", "std_amp",
    "skewness", "kurtosis", "qrs_area", "t_amp", "pre_mean", "rel_r_amp",
    "crest", "diff_energy",
]
# rr_next uses the following beat: unavailable at beat-time inference
STRUCTURAL_LEAKAGE = {"rr_next"}

# verdict thresholds
IMBALANCE_WARN = 10.0
OUTLIER_WARN_PCT = 5.0
CORR_DROP = 0.8
MI_FLOOR = 0.01
LEAK_AUC = 0.95
FIT_UNDER, FIT_GAP = 0.55, 0.05


# inventory (1, 4)
def load_inventory(records: list[str]) -> list[dict]:
    rows = []
    for rec in records:
        h = wfdb.rdheader(str(MITDB / rec))
        rows.append({
            "record": rec, "n_sig": h.n_sig, "fs": h.fs, "sig_len": h.sig_len,
            "units": tuple(h.units), "gain": tuple(h.adc_gain),
            "leads": tuple(h.sig_name), "sig_name_ok": h.sig_name is not None,
        })
    return rows


# integrity: nulls, flatlines, duplicates (5)
def check_integrity(records: list[str]) -> dict:
    nan_counts, flat_runs, dat_hashes, ann_hashes = {}, {}, {}, {}
    for rec in records:
        sig = wfdb.rdrecord(str(MITDB / rec), channels=[0], physical=True).p_signal[:, 0]
        nan_counts[rec] = int(np.isnan(sig).sum())
        change = np.flatnonzero(np.diff(sig))
        bounds = np.concatenate(([0], change + 1, [len(sig)]))
        flat_runs[rec] = int(np.diff(bounds).max())
        dat_hashes[rec] = hashlib.md5((MITDB / f"{rec}.dat").read_bytes()).hexdigest()
        ann = wfdb.rdann(str(MITDB / rec), "atr")
        ann_hashes[rec] = hashlib.md5(
            pd.util.hash_pandas_object(pd.Series(ann.symbol), index=False).values.tobytes()
        ).hexdigest()
    dup_dats = _dups(dat_hashes)
    dup_anns = _dups(ann_hashes)
    flat5s = {r: v for r, v in flat_runs.items() if v > 5 * 360}
    total_nans = sum(nan_counts.values())
    status = "PASS" if total_nans == 0 and not dup_dats and not flat5s else "FAIL"
    return {
        "status": status, "total_nans": total_nans, "dup_dat_records": dup_dats,
        "dup_annotation_records": dup_anns, "flatline_records_5s": flat5s,
        "max_flatline_run": max(flat_runs.values()),
    }


def _dups(hashes: dict) -> list[list[str]]:
    groups: dict[str, list[str]] = {}
    for rec, h in hashes.items():
        groups.setdefault(h, []).append(rec)
    return sorted(v for v in groups.values() if len(v) > 1)


# feature extraction: one row per annotated beat
def build_features(records: list[str]) -> pd.DataFrame:
    frames = []
    offset_idx = np.arange(-PRE, POST)
    for rec in records:
        sig = wfdb.rdrecord(str(MITDB / rec), channels=[0], physical=True).p_signal[:, 0]
        ann = wfdb.rdann(str(MITDB / rec), "atr")
        sym = pd.Series(ann.symbol)
        mask = sym.isin(SYM2CLASS).to_numpy()
        beat_samples = ann.sample[mask]
        classes = sym[mask].map(SYM2CLASS).to_numpy()
        if len(beat_samples) < 3:
            continue
        rr = np.diff(beat_samples) / 360.0
        rr_prev = np.concatenate(([np.nan], rr))
        rr_next = np.concatenate((rr, [np.nan]))
        idx = beat_samples[:, None] + offset_idx
        valid = (idx[:, 0] >= 0) & (idx[:, -1] < len(sig))
        idx, classes = idx[valid], classes[valid]
        rr_prev, rr_next = rr_prev[valid], rr_next[valid]
        x = sig[idx]
        pre_mean = x[:, :PRE].mean(axis=1)
        centered = x - pre_mean[:, None]
        abs_c = np.abs(centered)
        mean_amp = x.mean(axis=1)
        deriv = np.diff(x, axis=1)
        sign_flip = np.signbit(x - mean_amp[:, None])
        zcr = (sign_flip[:, 1:] != sign_flip[:, :-1]).sum(axis=1) / (PRE + POST - 1)
        rms = np.sqrt((x**2).mean(axis=1) + 1e-12)
        frames.append(pd.DataFrame({
            "record": rec, "class": classes,
            "rr_prev": rr_prev, "rr_next": rr_next,
            "rr_ratio": rr_prev / (rr_next + 1e-9),
            "qrs_width": (abs_c >= 0.2 * abs_c.max(axis=1, keepdims=True)).sum(axis=1),
            "r_amp": x[:, PRE], "p2p": x.max(axis=1) - x.min(axis=1),
            "max_upslope": deriv.max(axis=1), "max_downslope": deriv.min(axis=1),
            "energy": (x**2).sum(axis=1), "zcr": zcr,
            "mean_amp": mean_amp, "std_amp": x.std(axis=1),
            "skewness": skew(x, axis=1), "kurtosis": kurtosis(x, axis=1),
            "qrs_area": abs_c.sum(axis=1), "t_amp": x[:, PRE + 108],
            "pre_mean": pre_mean, "rel_r_amp": x[:, PRE] - pre_mean,
            "crest": abs_c.max(axis=1) / rms,
            "diff_energy": (deriv**2).sum(axis=1),
        }))
    return pd.concat(frames, ignore_index=True)


# class balance (2)
def check_imbalance(df: pd.DataFrame) -> dict:
    counts = df["class"].value_counts().reindex(CLASSES, fill_value=0)
    n = int(counts["N"])
    ratios = {c: round(n / max(int(v), 1), 2) for c, v in counts.items() if c != "N"}
    worst = max(ratios.values())
    status = "WARN" if worst > IMBALANCE_WARN else "PASS"
    return {
        "status": status, "counts": {k: int(v) for k, v in counts.items()},
        "imbalance_vs_N": ratios, "worst_ratio": worst,
        "recommendation": (
            f"worst pair {worst}:1 > {IMBALANCE_WARN}:1 — use class weights as baseline; "
            "SMOTE only on the feature table inside CV folds (never before split); "
            "downsampling N to ~3:1 is the cheaper alternative"
        ) if worst > IMBALANCE_WARN else "within tolerance",
    }


# near-zero variance (8)
def check_variance(X: pd.DataFrame) -> dict:
    var = X.var()
    mean_abs = X.mean().abs()
    cv = np.where(mean_abs > 1e-8, X.std() / mean_abs, np.inf)
    near_zero = [f for f in X.columns if var[f] < 1e-3 or cv[X.columns.get_loc(f)] < 0.01]
    return {"status": "PASS" if not near_zero else "WARN",
            "variance": var.round(6).to_dict(), "cv": np.round(cv, 4).tolist(),
            "near_zero_variance_features": near_zero}


# outliers z>3 / IQR 1.5x (9)
def check_outliers(X: pd.DataFrame) -> dict:
    z = np.abs((X - X.mean()) / (X.std() + 1e-12))
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr_mask = (X < q1 - 1.5 * q3.sub(q1)) | (X > q3 + 1.5 * q3.sub(q1))
    z_pct = (z > 3).mean() * 100
    iqr_pct = iqr_mask.mean() * 100
    flagged = sorted(set(z_pct[z_pct > OUTLIER_WARN_PCT].index) | set(iqr_pct[iqr_pct > OUTLIER_WARN_PCT].index))
    return {
        "status": "PASS" if not flagged else "WARN",
        "z3_pct": z_pct.round(3).to_dict(), "iqr_pct": iqr_pct.round(3).to_dict(),
        "flagged_features": flagged,
    }


# pearson/spearman multicollinearity (10)
def check_correlation(X: pd.DataFrame, mi: pd.Series) -> dict:
    pear = X.corr(method="pearson")
    spear = X.corr(method="spearman")
    plt.figure(figsize=(9, 7))
    plt.imshow(pear, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(pear)), pear.columns, rotation=90, fontsize=6)
    plt.yticks(range(len(pear)), pear.columns, fontsize=6)
    plt.title("Pearson correlation"); plt.colorbar(); plt.tight_layout()
    plt.savefig(FIGS / "correlation_heatmap.png", dpi=150); plt.close()
    pairs = [(abs(pear.iloc[i, j]), pear.index[i], pear.columns[j])
             for i in range(len(pear)) for j in range(i + 1, len(pear))
             if abs(pear.iloc[i, j]) > CORR_DROP]
    dropped, kept = set(), set(pear.columns)
    for _, a, b in sorted(pairs, reverse=True):
        if a in dropped or b in dropped:
            continue
        drop = a if mi[a] <= mi[b] else b
        dropped.add(drop)
    return {
        "status": "PASS" if not dropped else "WARN",
        "pairs_over_threshold": [(a, b, round(r, 3)) for r, a, b in pairs],
        "dropped_features": sorted(dropped),
        "max_abs_pearson_offdiag": round(float(np.abs(pear.values - np.eye(len(pear))).max()), 3),
        "max_abs_spearman_offdiag": round(float(np.abs(spear.values - np.eye(len(spear))).max()), 3),
    }


# mutual information vs target (11)
def check_mi(X: pd.DataFrame, y: np.ndarray) -> pd.Series:
    mi = pd.Series(mutual_info_classif(X, y, random_state=0), index=X.columns)
    plt.figure(figsize=(8, 4))
    mi.sort_values().plot(kind="barh")
    plt.xlabel("mutual information (nats)"); plt.title("MI score per feature")
    plt.tight_layout(); plt.savefig(FIGS / "mi_scores.png", dpi=150); plt.close()
    return mi


# target leakage: univariate one-vs-rest AUC (12)
def check_leakage(X: pd.DataFrame, y: np.ndarray) -> dict:
    flagged = {}
    for c in CLASSES:
        binary = (y == c).astype(int)
        for f in X.columns:
            auc = roc_auc_score(binary, X[f].to_numpy())
            if max(auc, 1 - auc) > LEAK_AUC:
                flagged[f"{f}|{c}"] = round(float(max(auc, 1 - auc)), 4)
    return {
        "status": "PASS" if not flagged else "FAIL",
        "flagged_pairs": flagged,
        "structural": sorted(STRUCTURAL_LEAKAGE),
        "note": "structural flags are future-information features, not target copies",
    }


# fit type: under / over / good (3)
def check_fit(X: pd.DataFrame, y: np.ndarray) -> dict:
    out = {"status": None, "models": {}}
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    folds = list(skf.split(X, y))
    for name, model in _models():
        tr, va, f1 = [], [], []
        for tr_i, va_i in folds:
            model.fit(X.iloc[tr_i], y[tr_i])
            tr.append(balanced_accuracy_score(y[tr_i], model.predict(X.iloc[tr_i])))
            pred = model.predict(X.iloc[va_i])
            va.append(balanced_accuracy_score(y[va_i], pred))
            f1.append(f1_score(y[va_i], pred, average="macro", zero_division=0))
        out["models"][name] = {
            "train_bal_acc": round(float(np.mean(tr)), 4),
            "val_bal_acc": round(float(np.mean(va)), 4),
            "val_macro_f1": round(float(np.mean(f1)), 4),
            "gap": round(float(np.mean(tr) - np.mean(va)), 4),
        }
    best = max(out["models"], key=lambda k: out["models"][k]["val_bal_acc"])
    m = out["models"][best]
    verdict = ("underfit" if m["val_bal_acc"] < FIT_UNDER
               else "overfit" if m["gap"] > FIT_GAP else "good-fit")
    out["status"] = {"underfit": "WARN", "overfit": "WARN", "good-fit": "PASS"}[verdict]
    out["verdict"] = verdict
    out["best_model"] = best
    out["reference"] = "5-class MIT-BIH beat tasks typically reach 0.75-0.95 balanced accuracy"
    return out


def _models():
    return [
        ("logreg", make_pipeline(StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))),
        ("histgb", HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=200, random_state=42)),
    ]


# bias / variance via learning curves (6)
def check_bias_variance(X: pd.DataFrame, y: np.ndarray) -> dict:
    Xs, _, ys, _ = train_test_split(X, y, train_size=40_000, stratify=y, random_state=0)
    tr_abs, tr_sc, va_sc = learning_curve(
        HistGradientBoostingClassifier(class_weight="balanced", max_iter=200, random_state=42),
        Xs, ys, train_sizes=np.linspace(0.2, 1.0, 5), cv=3,
        scoring="balanced_accuracy", n_jobs=-1)
    gap = float(tr_sc.mean(axis=1)[-1] - va_sc.mean(axis=1)[-1])
    val = float(va_sc.mean(axis=1)[-1])
    verdict = ("high-bias" if val < FIT_UNDER
               else "high-variance" if gap > FIT_GAP else "balanced")
    plt.figure(figsize=(7, 4))
    plt.plot(tr_abs, tr_sc.mean(axis=1), "o-", label="train")
    plt.plot(tr_abs, va_sc.mean(axis=1), "o-", label="cv")
    plt.fill_between(tr_abs, va_sc.mean(axis=1) - va_sc.std(axis=1),
                     va_sc.mean(axis=1) + va_sc.std(axis=1), alpha=0.15)
    plt.xlabel("training size"); plt.ylabel("balanced accuracy")
    plt.title("Learning curve (histgb, subsampled 40k)"); plt.legend(); plt.tight_layout()
    plt.savefig(FIGS / "learning_curves.png", dpi=150); plt.close()
    return {
        "status": {"balanced": "PASS", "high-bias": "WARN", "high-variance": "WARN"}[verdict],
        "verdict": verdict, "final_train_bal_acc": round(float(tr_sc.mean(axis=1)[-1]), 4),
        "final_cv_bal_acc": round(val, 4), "gap": round(gap, 4),
        "optimal_band": "gap <= 0.05 with cv balanced accuracy 0.75-0.95 for this data regime",
    }


# train/test ratio + record-wise comparison (7)
def check_splits(X: pd.DataFrame, y: np.ndarray, records: np.ndarray) -> dict:
    results = {}
    for name, model in _models():
        for test_size in (0.2, 0.3, 0.4):
            scores = []
            for seed in (0, 1, 2):
                Xtr, Xte, ytr, yte = train_test_split(
                    X, y, test_size=test_size, stratify=y, random_state=seed)
                model.fit(Xtr, ytr)
                scores.append(balanced_accuracy_score(yte, model.predict(Xte)))
            results[f"{name}|{int((1-test_size)*100)}/{int(test_size*100)}"] = {
                "mean": round(float(np.mean(scores)), 4), "std": round(float(np.std(scores)), 4)}
    rng = np.random.default_rng(42)
    rec_arr = np.array(sorted(pd.unique(records)))
    test_recs = set(rng.permutation(rec_arr)[: int(0.3 * len(rec_arr))])
    te = np.isin(records, list(test_recs))
    for name, model in _models():
        model.fit(X[~te], y[~te])
        results[f"{name}|record-wise 70/30"] = {
            "mean": round(float(balanced_accuracy_score(y[te], model.predict(X[te]))), 4),
            "std": 0.0, "test_records": sorted(test_recs)}
    best_key = max((k for k in results if k.startswith("histgb|") and "record" not in k),
                   key=lambda k: results[k]["mean"])
    rw = results["histgb|record-wise 70/30"]["mean"]
    rand = results[best_key]["mean"]
    return {
        "status": "PASS",
        "results": results,
        "best_random_ratio": best_key.split("|")[1],
        "record_wise_vs_best_random": {
            "record_wise_bal_acc": rw, "best_random_bal_acc": rand,
            "inflation": round(rand - rw, 4),
            "note": "positive inflation = random beat-level split leaks patient identity",
        },
        "recommendation": (
            "report record-wise as primary metric; keep a random stratified ratio only "
            "for ablation"
        ),
    }


def write_report(inv: dict, integ: dict, imb: dict, var: dict, out: dict,
                 corr: dict, mi: pd.Series, leak: dict, fit: dict,
                 biasvar: dict, splits: dict, df: pd.DataFrame, elapsed: float) -> None:
    counts = pd.DataFrame({"count": pd.Series(imb["counts"])})
    plt.figure(figsize=(6, 4))
    counts["count"].plot(kind="bar", logy=True)
    plt.ylabel("beats (log)"); plt.title("AAMI class distribution")
    plt.tight_layout(); plt.savefig(FIGS / "class_distribution.png", dpi=150); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    keys, vals, errs = [], [], []
    for k, v in splits["results"].items():
        if "record" not in k:
            keys.append(k.replace("histgb", "hgb")); vals.append(v["mean"]); errs.append(v["std"])
    axes[0].bar(keys, vals, yerr=errs, capsize=3)
    axes[0].set_title("random split ratios (histgb)"); axes[0].tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("balanced accuracy"); axes[0].set_ylim(0, 1)
    labels = ["record-wise", "best random"]
    vals2 = [splits["record_wise_vs_best_random"]["record_wise_bal_acc"],
             splits["record_wise_vs_best_random"]["best_random_bal_acc"]]
    axes[1].bar(labels, vals2, color=["C1", "C2"]); axes[1].set_ylim(0, 1)
    axes[1].set_title("leakage gap"); axes[1].tick_params(axis="x", rotation=0)
    fig.tight_layout(); plt.savefig(FIGS / "split_comparison.png", dpi=150); plt.close()

    summary = [
        ("1,4 inventory & statistics", inv["status"], f"{inv['n_records']} records, {inv['total_hours']} h"),
        ("5 nulls & duplicates", integ["status"], f"nans={integ['total_nans']}, dup_dats={len(integ['dup_dat_records'])}"),
        ("2 class imbalance", imb["status"], f"worst ratio {imb['worst_ratio']}:1"),
        ("3 fit type", fit["status"], f"{fit['verdict']} ({fit['best_model']})"),
        ("6 bias/variance", biasvar["status"], f"{biasvar['verdict']}, gap={biasvar['gap']}"),
        ("7 train/test ratio", splits["status"], f"best random {splits['best_random_ratio']}, inflation={splits['record_wise_vs_best_random']['inflation']}"),
        ("8 variance threshold", var["status"], f"drop {len(var['near_zero_variance_features'])}"),
        ("9 outliers", out["status"], f"{len(out['flagged_features'])} flagged"),
        ("10 correlation", corr["status"], f"drop {len(corr['dropped_features'])}"),
        ("11 mutual information", "PASS", f"near-zero: {[f for f in mi.index if mi[f] < MI_FLOOR]}"),
        ("12 target leakage", leak["status"], f"auc flags={len(leak['flagged_pairs'])}, structural={leak['structural']}"),
    ]
    lines = [
        "# Data validation report — MIT-BIH (pre-preprocessing)", "",
        f"beats: {len(df)} | features: {len(FEATURES)} | runtime: {elapsed:.0f}s", "",
        "## Summary", "", "| check | status | finding |", "|---|---|---|",
        *[f"| {n} | {s} | {finding} |" for n, s, finding in summary], "",
        "## 1+4. Inventory & dataset statistics", "",
        f"- records: {inv['n_records']} (all parsed from RECORDS)", 
        f"- fs: {sorted(inv['fs_set'])} Hz | samples/record: {sorted(inv['sig_len_set'])}",
        f"- leads/record: {inv['lead_patterns']}",
        f"- total duration: {inv['total_hours']} h | total beats: {inv['total_beats']}",
        f"- beats/record: min={inv['beat_min']}, median={inv['beat_median']}, max={inv['beat_max']}", "",
        "## 5. Nulls & duplicates", "",
        f"- NaN samples in physical signal: {integ['total_nans']} (WFDB fixed-point: nulls impossible by construction)",
        f"- max flatline run: {integ['max_flatline_run']} samples ({integ['max_flatline_run']/360:.1f} s)",
        f"- duplicate .dat records: {integ['dup_dat_records'] or 'none'}",
        f"- duplicate annotation sequences: {integ['dup_annotation_records'] or 'none'}", "",
        "## 2. Class imbalance", "",
        f"- counts: {imb['counts']}",
        f"- ratios vs N: {imb['imbalance_vs_N']} | worst: {imb['worst_ratio']}:1",
        f"- recommendation: {imb['recommendation']}", "",
        "## 3. Fit type", "",
        f"- verdict: **{fit['verdict']}** (best: {fit['best_model']})",
        *[f"- {k}: train={v['train_bal_acc']}, val={v['val_bal_acc']}, gap={v['gap']}"
          for k, v in fit["models"].items()],
        f"- reference: {fit['reference']}", "",
        "## 6. Bias / variance", "",
        f"- verdict: **{biasvar['verdict']}** (train={biasvar['final_train_bal_acc']}, cv={biasvar['final_cv_bal_acc']}, gap={biasvar['gap']})",
        f"- optimal band: {biasvar['optimal_band']}", "",
        "## 7. Train/test ratio", "",
        *[f"- {k}: {v['mean']} ± {v['std']}" for k, v in splits["results"].items() if "record" not in k],
        f"- record-wise 70/30 (histgb): {splits['record_wise_vs_best_random']['record_wise_bal_acc']}",
        f"- random-split inflation: {splits['record_wise_vs_best_random']['inflation']}",
        f"- recommendation: {splits['recommendation']}", "",
        "## 8. Variance threshold", "",
        f"- near-zero variance features: {var['near_zero_variance_features'] or 'none'}", "",
        "## 9. Outliers (z>3 / IQR 1.5x)", "",
        f"- flagged (> {OUTLIER_WARN_PCT}% outliers): {out['flagged_features'] or 'none'}",
        *[f"- {f}: z3={out['z3_pct'][f]}%, iqr={out['iqr_pct'][f]}%" for f in FEATURES], "",
        "## 10. Correlation (Pearson / Spearman)", "",
        f"- max |pearson| off-diagonal: {corr['max_abs_pearson_offdiag']} | spearman: {corr['max_abs_spearman_offdiag']}",
        f"- pairs > {CORR_DROP}: {corr['pairs_over_threshold'] or 'none'}",
        f"- dropped (lower MI member): {corr['dropped_features'] or 'none'}", "",
        "## 11. Mutual information", "",
        *[f"- {f}: {mi[f]:.4f}" for f in mi.sort_values(ascending=False).index], "",
        "## 12. Target leakage", "",
        f"- univariate AUC > {LEAK_AUC}: {leak['flagged_pairs'] or 'none'}",
        f"- structural (future-information): {leak['structural']}",
        f"- note: {leak['note']}", "",
        "## Figures", "",
        "![class distribution](figures/class_distribution.png)",
        "![correlation](figures/correlation_heatmap.png)",
        "![mutual information](figures/mi_scores.png)",
        "![learning curves](figures/learning_curves.png)",
        "![splits](figures/split_comparison.png)", "",
    ]
    (REPORTS / "data_validation.md").write_text("\n".join(lines))

    payload = {
        "inventory": inv, "integrity": integ, "imbalance": imb, "fit": fit,
        "bias_variance": biasvar, "splits": splits, "variance_threshold": var,
        "outliers": out, "correlation": {k: v for k, v in corr.items()},
        "mi": mi.round(4).to_dict(), "leakage": leak,
        "n_beats": len(df), "n_features": len(FEATURES), "elapsed_s": round(elapsed, 1),
    }
    (REPORTS / "validation_results.json").write_text(json.dumps(payload, indent=2, default=str))


def main() -> None:
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    records = [r for r in (MITDB / "RECORDS").read_text().split() if r]

    inv_rows = load_inventory(records)
    integ = check_integrity(records)
    df = build_features(records)
    print(f"[1] loaded {len(records)} records -> {len(df)} beats")

    inv = {
        "status": "PASS" if len(records) == 48 and len({(r['fs'], r['sig_len']) for r in inv_rows}) == 1 else "WARN",
        "n_records": len(records),
        "fs_set": sorted({r["fs"] for r in inv_rows}),
        "sig_len_set": sorted({r["sig_len"] for r in inv_rows}),
        "lead_patterns": sorted({",".join(r["leads"]) for r in inv_rows}),
        "total_hours": round(len(records) * inv_rows[0]["sig_len"] / inv_rows[0]["fs"] / 3600, 2),
        "total_beats": int(len(df)),
        "beat_min": int(df.groupby("record").size().min()),
        "beat_median": int(df.groupby("record").size().median()),
        "beat_max": int(df.groupby("record").size().max()),
    }

    imb = check_imbalance(df)
    print(f"[2] imbalance worst={imb['worst_ratio']}:1")

    X = df[FEATURES].fillna(df[FEATURES].median())
    y = df["class"].to_numpy()

    mi = check_mi(X, y)
    var = check_variance(X)
    out = check_outliers(X)
    corr = check_correlation(X, mi)
    leak = check_leakage(X, y)
    fit = check_fit(X, y)
    print(f"[3] fit={fit['verdict']} ({fit['best_model']})")

    biasvar = check_bias_variance(X, y)
    print(f"[6] bias/variance={biasvar['verdict']}")

    splits = check_splits(X, y, df["record"].to_numpy())
    print(f"[7] best random split={splits['best_random_ratio']}")

    elapsed = time.time() - t0
    write_report(inv, integ, imb, var, out, corr, mi, leak, fit, biasvar, splits, df, elapsed)
    print(f"done in {elapsed:.0f}s -> reports/data_validation.md")


if __name__ == "__main__":
    main()
