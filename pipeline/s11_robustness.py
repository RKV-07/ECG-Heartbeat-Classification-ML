"""Stage 11 - robustness: AWGN SNR sweep on DS2.

Output: artifacts/s11/robustness.parquet; outputs/figures/robustness.png; outputs/reports/robustness.md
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

from pipeline.common import (StageIO, load_config, log, path_of, read_lead,
                             read_annotations, apply_thresholds)
from pipeline.s02_denoise_detect import (dwt_denoise, frft_block_mag, blank_around,
                                          detect_r, detect_pt)
from pipeline.s03_segment import match_detections
from pipeline.s04_features import compute_features

SNR_LEVELS = [0, 5, 10, 15, 20]


def add_awgn(sig: np.ndarray, snr_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    sig = np.asarray(sig, dtype=float)
    power = float(np.mean(sig ** 2))
    noise_power = power / (10 ** (snr_db / 10.0)) if snr_db != float("inf") else 0.0
    noise = rng.normal(0.0, np.sqrt(max(noise_power, 1e-12)), size=sig.shape)
    return sig + noise


def snr_levels() -> list[int]:
    return list(SNR_LEVELS)


def _noisy_record_peaks(record: str, cfg: dict, snr_db: float, rng: np.random.Generator):
    sig = read_lead(cfg, record) + 0  # copy
    sig = add_awgn(sig, snr_db, rng)
    dwt = cfg["dwt"]
    den = dwt_denoise(sig, dwt)
    mag = frft_block_mag(den, cfg)
    found_r = detect_r(mag, cfg)
    r_peaks = np.asarray([p for p, _ in found_r], dtype=int)
    if r_peaks.size == 0:
        return []
    rows = [{"record": record, "kind": "R", "sample": int(p), "score": float(v)}
            for p, v in found_r]
    pt_mag = frft_block_mag(blank_around(den, r_peaks, cfg), cfg)
    for kind, found in zip(("P", "T"), detect_pt(pt_mag, r_peaks, cfg)):
        rows += [{"record": record, "kind": kind, "sample": int(p)} for p, _ in found]
    return rows


def run(cfg: dict) -> dict:
    from pipeline.common import mitdb_records
    try:
        mitdb_records(cfg)
    except FileNotFoundError:
        log("s11: mitdb not available; skipping robustness (needs raw signals). "
            "Include mitdb/ in the tar to enable it.")
        return {}
    io = StageIO("s11", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s11: cached, skipping")
        return {}

    import joblib
    prep_json = json.loads((path_of(cfg, "artifacts") / "s05" / "prep.json").read_text())
    cols = prep_json["selected_features"]
    model = None
    scaler = None
    mpath = path_of(cfg, "outputs") / "models" / "lgbm.joblib"
    if mpath.exists():
        model = joblib.load(mpath)
    spath = path_of(cfg, "artifacts") / "s05" / "scaler.joblib"
    if spath.exists():
        scaler = joblib.load(spath)

    from pipeline.common import split_records
    ds2 = split_records(cfg)[1]
    rng = np.random.default_rng(cfg.get("seed", 42))

    rows = []
    for snr in SNR_LEVELS:
        y_true_all, y_pred_all = [], []
        for rec in ds2:
            try:
                peaks = _noisy_record_peaks(rec, cfg, snr, rng)
            except Exception as e:
                log(f"s11: {rec} snr {snr} failed: {e}")
                continue
            r_dets = np.asarray([p["sample"] for p in peaks if p["kind"] == "R"], dtype=int)
            ann_samples, ann_syms = read_annotations(cfg, rec)
            # AAMI map
            from pipeline.common import aami_map as _aami_map
            sym2cls, _ = _aami_map(cfg)
            pairs = match_detections(r_dets, ann_samples, tol=cfg["detection"]["tolerance_ms"] * cfg["fs"] // 1000)
            if not pairs:
                continue
            # build segments manually: 72/144 around detected R
            pre = cfg["beat"]["pre_ms"] * cfg["fs"] // 1000
            post = cfg["beat"]["post_ms"] * cfg["fs"] // 1000
            sig = add_awgn(read_lead(cfg, rec), snr, rng)
            segs = []
            sample_dets = []
            anns = []
            syms = []
            aamis = []
            splits = []
            for det_sample, ann_idx in pairs:
                d = int(det_sample)
                lo = d - pre
                hi = d + post
                if lo < 0 or hi > sig.size:
                    continue
                segs.append(sig[lo:hi])
                sample_dets.append(d)
                anns.append(int(ann_samples[ann_idx]))
                syms.append(ann_syms[ann_idx])
                aami = sym2cls.get(ann_syms[ann_idx], "Q")
                if aami in ("Q", "S"):
                    aami = "N"  # Q/S folded into N for the deployed 3-class model
                aamis.append(aami)
                splits.append("DS2")
            if not segs:
                continue
            seg_arr = np.asarray(segs, dtype=np.float32)
            sd = np.asarray(sample_dets, dtype=np.int64)
            feats = compute_features(seg_arr, sd, cfg["fs"])
            # drop first/last per record for NaN-free (single record here, so keep all but NaN rows)
            feats = feats.reset_index(drop=True)
            feats["sample_det"] = sd[: len(feats)]
            feats["aami"] = aamis[: len(feats)]
            # det_score from the noisy detector magnitudes (same recipe as s05)
            if "det_score" in cols:
                rscores = {int(p["sample"]): p["score"] for p in peaks
                           if p["kind"] == "R" and "score" in p}
                s = feats["sample_det"].map(lambda d: rscores.get(int(d), np.nan))
                s = pd.Series(s.to_numpy(dtype=float))
                feats["det_score"] = ((s - s.mean()) / (s.std(ddof=0) + 1e-9)).fillna(0.0)
            # predict: scaled features, raw argmax (same rule as s08)
            if model is not None:
                Xraw = feats[cols].fillna(0).to_numpy(float)
                X = scaler.transform(Xraw) if scaler is not None else Xraw
                proba = model.predict_proba(X)
                pred = apply_thresholds(proba, list(model.classes_), None)
                from sklearn.metrics import balanced_accuracy_score
                try:
                    ba = float(balanced_accuracy_score(feats["aami"].to_numpy(), pred))
                except Exception:
                    ba = float("nan")
                y_true_all.extend(list(feats["aami"].to_numpy()))
                y_pred_all.extend(list(pred))
        if y_true_all:
            from sklearn.metrics import balanced_accuracy_score, f1_score
            ba = float(balanced_accuracy_score(y_true_all, y_pred_all))
            mf1 = float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0))
        else:
            ba, mf1 = float("nan"), float("nan")
        rows.append({"snr_db": snr, "balanced_accuracy": ba, "macro_f1": mf1,
                     "n_beats": len(y_true_all)})
        log(f"s11: snr={snr}dB ba={ba:.4f} macro_f1={mf1:.4f}")

    df = pd.DataFrame(rows)
    io.write_parquet(df, "robustness.parquet")
    # figure
    fig, ax = plt.subplots()
    ax.plot(df["snr_db"], df["balanced_accuracy"], marker="o", label="balanced_acc")
    ax.plot(df["snr_db"], df["macro_f1"], marker="s", label="macro_f1")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("score")
    ax.legend()
    fig.tight_layout()
    fig_path = path_of(cfg, "outputs") / "figures" / "robustness.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)
    lines = ["# Robustness (AWGN)", "", df.to_string(index=False)]
    (path_of(cfg, "outputs") / "reports").mkdir(parents=True, exist_ok=True)
    (path_of(cfg, "outputs") / "reports" / "robustness.md").write_text("\n".join(lines), encoding="utf-8")
    io.write_text("\n".join(lines), "robustness.md")
    log("s11: robustness complete")
    return {"levels": SNR_LEVELS}


if __name__ == "__main__":
    run(load_config())
