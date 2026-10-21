"""Stage 02 - DWT denoise + block-FrFT enhancement + TERMA fusion detector.

Output: artifacts/s02/peaks.parquet
    record  str     MIT-BIH record id
    kind    str     R / P / T
    sample  int     detection sample index (R peaks are raw fusion argmax - the
                    fusion apex is already annotation-aligned; never refine it)
    score   float   magnitude at the candidate (QC only)

Per record, Paper 1 "Signal filtering" + "fusion algorithm":
  1. DWT denoise: db4 to level 9 (~0.5 Hz baseline drift), keep details
     D4-D8 (0.7-22.5 Hz band); zero the approximation and all other details.
  2. Enhancement: FrFT magnitude at alpha=0.01 applied in non-overlapping blocks
     (frft.block_samples). Whole-record FrFT diffracts ~100 samples at this
     order and destroys apex alignment; blocks keep the transform local.
  3. TERMA R (W1=140 ms event MA vs W2=400 ms cycle MA + beta*mean):
     rectangular pulse -> blocks; candidate = argmax of the magnitude inside a
     block; refractory 350 ms - candidates inside the refractory replace the
     previous peak only if their magnitude is larger, else they are dropped.
  4. P/T: zero blank_pre/blank_post around each R, re-enhance, repeat TERMA
     with W3=80 ms / W4=400 ms, then assign each block maximum by its nearest
     R: before that R within pr_max_ms -> P, after it within rt_max_ms -> T.
     One P and one T are kept per R (larger magnitude wins). MIT-BIH has no
     P/T annotations, so P/T are coverage-only downstream, never scored as SE.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from pipeline.common import (
    StageIO, load_config, log, parallel, read_lead, resolve_records,
    samples_between_ms,
)

import pywt                                            # noqa: E402
from scipy.ndimage import uniform_filter1d             # noqa: E402


# denoise + enhance


def dwt_denoise(sig: np.ndarray, dwt: dict) -> np.ndarray:
    """Approximation-free reconstruction from the kept detail levels only."""
    baseline = int(dwt["baseline_level"])
    keep = {int(k) for k in dwt["detail_levels"]}
    keep |= set(range(int(dwt["approx_level"]) + 1, baseline))
    coef = list(pywt.wavedec(sig, dwt["wavelet"], level=baseline))
    parts = [np.zeros_like(coef[0])]                   # approximation removed
    for i in range(1, baseline + 1):                   # coef[1]=D9 ... coef[-1]=D1
        level = baseline - i + 1
        parts.append(coef[i] if level in keep else np.zeros_like(coef[i]))
    rec = pywt.waverec(parts, dwt["wavelet"])
    return rec[: len(sig)]


def frft_block_mag(sig: np.ndarray, cfg: dict) -> np.ndarray:
    """|FrFT| in non-overlapping blocks - keeps the alpha=0.01 transform local."""
    from pipeline.frft import frft_mag

    block = int(cfg["frft"]["block_samples"])
    mag = np.empty_like(sig)
    for lo in range(0, sig.size, block):
        hi = min(sig.size, lo + block)
        mag[lo:hi] = frft_mag(sig[lo:hi], float(cfg["frft"]["alpha"]))
    return mag


def blank_around(sig: np.ndarray, r_peaks: np.ndarray, cfg: dict) -> np.ndarray:
    """Zero the QRS spans around each R (P/T see the remaining waves only)."""
    pre = samples_between_ms(cfg, cfg["terma"]["blank_pre_ms"])
    post = samples_between_ms(cfg, cfg["terma"]["blank_post_ms"])
    sig = sig.copy()
    for r in r_peaks:
        lo = max(0, int(r) - pre)
        hi = min(sig.size, int(r) + post + 1)
        sig[lo:hi] = 0.0
    return sig


# TERMA


def moving_average(sig: np.ndarray, width: int) -> np.ndarray:
    return uniform_filter1d(sig, size=width, mode="nearest")


def pulse_blocks(pulse: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) spans of the True runs."""
    diff = np.diff(pulse.astype(np.int8))
    starts = list(np.flatnonzero(diff > 0) + 1)
    ends = list(np.flatnonzero(diff < 0))
    if pulse[0]:
        starts = [0] + starts
    if pulse[-1]:
        ends = ends + [len(pulse) - 1]
    return list(zip(starts, ends))


def terma_candidates(mag: np.ndarray, cfg: dict, w1: int, w2: int) -> list[tuple[int, float]]:
    """One block maximum per threshold crossing: (sample, magnitude)."""
    beta = float(cfg["terma"]["beta"])
    threshold = moving_average(mag, w2) + beta * mag.mean()
    out = []
    for s, e in pulse_blocks(moving_average(mag, w1) > threshold):
        rel = int(np.argmax(mag[s:e + 1]))
        out.append((s + rel, float(mag[s + rel])))
    return out


def detect_r(mag: np.ndarray, cfg: dict) -> list[tuple[int, float]]:
    """TERMA block maxima straightened by the refractory window (best wins)."""
    refr = samples_between_ms(cfg, cfg["terma"]["refractory_ms"])
    peaks: list[tuple[int, float]] = []
    for cand, val in terma_candidates(
            mag, cfg,
            samples_between_ms(cfg, cfg["terma"]["qrs_window_ms"]),
            samples_between_ms(cfg, cfg["terma"]["cycle_window_ms"])):
        if not peaks:
            peaks.append((cand, val))
        elif cand - peaks[-1][0] < refr:
            if val > peaks[-1][1]:
                peaks[-1] = (cand, val)
        else:
            peaks.append((cand, val))
    return peaks


def detect_pt(mag: np.ndarray, r_peaks: np.ndarray,
              cfg: dict) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Assign blanked-signal block maxima to P or T of their nearest R.

    Returns (P list, T list) with one best-magnitude entry per (R, side).
    """
    pr_max = samples_between_ms(cfg, cfg["terma"]["pr_max_ms"])
    rt_max = samples_between_ms(cfg, cfg["terma"]["rt_max_ms"])
    best = {"P": {}, "T": {}}
    for cand, val in terma_candidates(
            mag, cfg,
            samples_between_ms(cfg, cfg["terma"]["p_window_ms"]),
            samples_between_ms(cfg, cfg["terma"]["qt_window_ms"])):
        idx = int(np.searchsorted(r_peaks, cand))
        dist_next = int(r_peaks[idx]) - cand if idx < len(r_peaks) else 1 << 30
        dist_prev = cand - int(r_peaks[idx - 1]) if idx > 0 else 1 << 30
        if dist_next <= dist_prev:
            anchor, kind, dist = int(r_peaks[min(idx, len(r_peaks) - 1)]), "P", dist_next
            limit = pr_max
        else:
            anchor, kind, dist = int(r_peaks[idx - 1]), "T", dist_prev
            limit = rt_max
        if dist > limit:
            continue
        old = best[kind].get(anchor)
        if old is None or val > old[1]:
            best[kind][anchor] = (cand, val)
    return list(best["P"].values()), list(best["T"].values())


# stage


def _record_peaks(record: str, cfg: dict) -> list[dict]:
    sig = read_lead(cfg, record)
    den = dwt_denoise(sig, cfg["dwt"])
    mag = frft_block_mag(den, cfg)
    found_r = detect_r(mag, cfg)
    r_peaks = np.asarray([p for p, _ in found_r], dtype=int)
    if r_peaks.size == 0:
        return []
    rows = [{"record": record, "kind": "R", "sample": int(p), "score": float(v)}
            for p, v in found_r]
    pt_mag = frft_block_mag(blank_around(den, r_peaks, cfg), cfg)
    for kind, found in zip(("P", "T"), detect_pt(pt_mag, r_peaks, cfg)):
        rows += [{"record": record, "kind": kind, "sample": int(p), "score": float(v)}
                 for p, v in found]
    return rows


def run(cfg: dict) -> dict:
    io = StageIO("s02", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s02: cached, skipping")
        return _summary(io)

    records = resolve_records(cfg)
    rows = parallel(lambda r: _record_peaks(r, cfg), records,
                    cfg["runtime"]["n_jobs"], "s02: fusion detection")
    peaks = pd.DataFrame([row for chunk in rows for row in chunk])
    peaks = peaks.sort_values(["record", "sample"], kind="stable").reset_index(drop=True)
    io.write_parquet(peaks, "peaks.parquet")
    io.mark(records=len(records), counts=peaks["kind"].value_counts().to_dict())
    return _summary(io)


def _summary(io: StageIO) -> dict:
    peaks = io.read_parquet("peaks.parquet")
    counts = peaks.groupby("kind").size().to_dict()
    log("s02: per-kind peaks " +
        ", ".join(f"{k}={v:,}" for k, v in sorted(counts.items())))
    return {"counts": counts}


if __name__ == "__main__":
    run(load_config())
