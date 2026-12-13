"""Stage 02b - detector benchmark: fusion (raw) vs 5 library baselines.

Output: outputs/reports/detector_benchmark.md (+ tracked copy under reports/)
        artifacts/s02b/benchmark.parquet + coverage.parquet

Protocol (locked 2026-10-13, see AGENTS.md):
- References are the AAMI-mappable .atr beat annotations of the used records.
- TP: greedy one-to-one match within 30 ms (11 samples @360 Hz) of a reference.
- SE = TP/ref, +Pr = TP/detections, Err = (FP+FN)/ref (Paper 1 definitions).
- Every library detector is scored RAW (peaks as returned by the library) and
  REFINED (apex snap: butter-3 5-18 Hz filtfilt, argmax |x| within +-120 ms).
  Raw library outputs are not signal-domain argmax (median lags +14..+26
  samples for pan/ham, -12 for gqrs), so raw-only numbers would be a strawman
  against the ~99% literature comparability of the refined columns.
- Fusion peaks are used raw: the fusion argmax is already apex-aligned and
  refinement measurably hurts it. A refined fusion column is reported for
  transparency only.
- QRS is scored as SE; MIT-BIH has no P/T annotations, so P/T are reported as
  assignment coverage only (fraction of R detections with a P before them
  within pr_max_ms and a T after them within rt_max_ms), never as SE.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from pipeline.common import (
    StageIO, aami_map, load_config, log, parallel, read_annotations, read_lead,
    resolve_records, samples_between_ms, snap_apex,
)

REPO = Path(__file__).resolve().parents[1]


# references + scoring


def _beat_refs(cfg: dict, record: str) -> np.ndarray:
    sym2class, _ = aami_map(cfg)
    samples, symbols = read_annotations(cfg, record)
    return np.asarray([s for s, sym in zip(samples.tolist(), symbols)
                       if sym in sym2class], dtype=int)


def greedy_match(ref: np.ndarray, det: np.ndarray, tol: int) -> tuple[int, int, int]:
    """Greedy one-to-one nearest match within tol -> (tp, fp, fn)."""
    det = np.sort(np.asarray(det, dtype=int))
    used: np.ndarray = np.full(len(det), False)
    tp = 0
    for r in np.asarray(ref, dtype=int):
        lo = int(np.searchsorted(det, r - tol, side="left"))
        hi = int(np.searchsorted(det, r + tol, side="right"))
        if lo == hi:
            continue
        best, best_i = None, tol + 1
        for i in range(lo, hi):
            if used[i]:
                continue
            dist = abs(int(det[i]) - int(r))
            if dist < best_i:
                best, best_i = i, dist
        if best is not None:
            used[best] = True
            tp += 1
    return tp, len(det) - tp, len(ref) - tp


# detectors


def _detector_peaks(name: str, sig: np.ndarray, cfg: dict) -> np.ndarray:
    """Library peak arrays, as returned by the libraries (raw)."""
    if name == "pan_tompkins":
        from ecgdetectors import Detectors

        return np.asarray(Detectors(cfg["fs"]).pan_tompkins_detector(sig), dtype=int)
    if name == "hamilton":
        from ecgdetectors import Detectors

        return np.asarray(Detectors(cfg["fs"]).hamilton_detector(sig), dtype=int)
    if name == "two_average":
        from ecgdetectors import Detectors

        return np.asarray(Detectors(cfg["fs"]).two_average_detector(sig), dtype=int)
    if name == "xqrs":
        from wfdb import processing as wp

        xqrs = wp.XQRS(sig=sig, fs=cfg["fs"])
        xqrs.detect()
        return np.asarray(xqrs.qrs_inds, dtype=int)
    if name == "gqrs":
        from wfdb import processing as wp

        return np.asarray(wp.gqrs_detect(sig=sig, fs=cfg["fs"]), dtype=int)
    raise ValueError(f"unknown detector: {name}")


# benchmark


def _bench_record(record: str, cfg: dict, fusion_rows: pd.DataFrame,
                  baselines: list[str]) -> list[dict]:
    sig = read_lead(cfg, record)
    ref = _beat_refs(cfg, record)
    tol = samples_between_ms(cfg, cfg["detection"]["tolerance_ms"])
    fusion = np.sort(fusion_rows.loc[(fusion_rows["record"] == record)
                                     & (fusion_rows["kind"] == "R"),
                                     "sample"].to_numpy(dtype=int))
    out: list[dict] = []
    for name, raw in [("fusion", fusion)] + [(b, _detector_peaks(b, sig, cfg))
                                             for b in baselines]:
        for mode in ("raw", "refined"):
            det = raw if mode == "raw" else snap_apex(cfg, sig, raw)
            tp, fp, fn = greedy_match(ref, det, tol)
            out.append({
                "record": record, "detector": name, "mode": mode,
                "refs": len(ref), "dets": len(det), "tp": tp, "fp": fp, "fn": fn,
                "se": tp / max(1, len(ref)), "pos_pred": tp / max(1, len(det)),
                "err": (fp + fn) / max(1, len(ref)),
            })
    return out


def coverage_table(cfg: dict, fusion_rows: pd.DataFrame) -> pd.DataFrame:
    """P/T assignment coverage per record (MIT-BIH has no P/T annotations)."""
    pr_max = samples_between_ms(cfg, cfg["terma"]["pr_max_ms"])
    rt_max = samples_between_ms(cfg, cfg["terma"]["rt_max_ms"])
    rows = []
    for record, block in fusion_rows.groupby("record", sort=True):
        r = np.sort(block.loc[block["kind"] == "R", "sample"].to_numpy(dtype=int))
        p = np.sort(block.loc[block["kind"] == "P", "sample"].to_numpy(dtype=int))
        t = np.sort(block.loc[block["kind"] == "T", "sample"].to_numpy(dtype=int))
        p_end = np.searchsorted(p, r, side="right") - 1
        t_lo = np.searchsorted(t, r, side="left")
        with_p = np.asarray([p_end[i] >= 0 and r[i] - p[p_end[i]] <= pr_max
                             for i in range(len(r))]) if len(p) else np.zeros(len(r), bool)
        with_t = np.asarray([t_lo[i] < len(t) and t[t_lo[i]] - r[i] <= rt_max
                             for i in range(len(r))]) if len(t) else np.zeros(len(r), bool)
        rows.append({"record": record, "r": len(r), "p_cov": float(with_p.mean()),
                     "t_cov": float(with_t.mean())})
    return pd.DataFrame(rows)


def run(cfg: dict) -> dict:
    s02 = StageIO("s02", cfg)
    fusion_rows = s02.read_parquet("peaks.parquet")
    io = StageIO("s02b", cfg, force=cfg["runtime"].get("force", False))
    if io.fresh:
        log("s02b: cached, skipping")
        return _summary(io)

    records = resolve_records(cfg)
    baselines = list(cfg["detection"]["baselines"])
    per_rec = parallel(lambda r: _bench_record(r, cfg, fusion_rows, baselines),
                       records, cfg["runtime"]["n_jobs"], "s02b: benchmarking")
    table = pd.DataFrame([row for chunk in per_rec for row in chunk])
    io.write_parquet(table, "benchmark.parquet")
    coverage = coverage_table(cfg, fusion_rows.loc[fusion_rows["record"].isin(records)])
    io.write_parquet(coverage, "coverage.parquet")

    report = _report_text(cfg, table, coverage, records)
    io.write_report(report, "reports/detector_benchmark.md")
    tracked = REPO / "reports"
    tracked.mkdir(parents=True, exist_ok=True)
    (tracked / "detector_benchmark.md").write_text(report, encoding="utf-8")
    io.mark(records=len(records), detectors=["fusion"] + baselines)
    return _summary(io)


def _summary(io: StageIO) -> dict:
    table = io.read_parquet("benchmark.parquet")
    pooled = table.groupby(["detector", "mode"])[["se", "pos_pred", "err"]].mean()
    log("s02b: pooled mean per detector/mode\n" + pooled.round(4).to_string())
    return {"pooled": pooled}


def _report_text(cfg: dict, table: pd.DataFrame, coverage: pd.DataFrame,
                 records: list[str]) -> str:
    """Report body: protocol, pooled table, per-record extremes, P/T coverage."""
    pooled = (table.groupby(["detector", "mode"])[["se", "pos_pred", "err"]]
              .mean().reset_index())
    lines = [
        "# Detector benchmark (fusion vs library baselines)", "",
        f"records: {len(records)} | TP tolerance: {cfg['detection']['tolerance_ms']} ms "
        f"(greedy one-to-one) | beat refs: AAMI-mappable .atr annotations", "",
        "## Protocol", "",
        "- Every library detector is scored **raw** and **refined** (apex snap: "
        "butter-3 5-18 Hz filtfilt, argmax |x| within +-120 ms of the raw peak).",
        "- Raw library outputs are not signal-domain argmax (median lag +14..+26 "
        "samples for pan/ham, -12 for gqrs); refined columns restore literature "
        "comparability.",
        "- **Fusion peaks are used raw** - the fusion argmax is already "
        "apex-aligned; refinement hurts it, its refined column is transparency only.",
        "- SE = TP/refs, +Pr = TP/dets, Err = (FP+FN)/refs (Paper 1 definitions).",
        "- MIT-BIH has no P/T annotations: P/T are coverage stats only, never SE.", "",
        "## Pooled SE (+Pr, Err) - mean over records (%)", "",
        "| detector | mode | SE | +Pr | Err |",
        "|---|---|---|---|---|",
    ]
    for _, row in pooled.iterrows():
        lines.append(f"| {row['detector']} | {row['mode']} | "
                     f"{row['se'] * 100:.2f} | {row['pos_pred'] * 100:.2f} | "
                     f"{row['err'] * 100:.2f} |")
    lines += ["", "## Fusion per-record extremes (raw mode)", "",
              "### worst SE"]
    fr = table[(table["detector"] == "fusion") & (table["mode"] == "raw")]
    for _, row in fr.sort_values("se").head(8).iterrows():
        lines.append(f"- {row['record']}: SE {row['se'] * 100:.2f}, "
                     f"+Pr {row['pos_pred'] * 100:.2f}, Err {row['err'] * 100:.2f} "
                     f"(refs {row['refs']}, dets {row['dets']})")
    lines += ["", "### best SE"]
    for _, row in fr.sort_values("se", ascending=False).head(5).iterrows():
        lines.append(f"- {row['record']}: SE {row['se'] * 100:.2f}, "
                     f"+Pr {row['pos_pred'] * 100:.2f}, Err {row['err'] * 100:.2f} "
                     f"(refs {row['refs']}, dets {row['dets']})")
    lines += ["", "## P/T assignment coverage (no annotations exist)", "",
              "| record | R dets | P coverage | T coverage |", "|---|---|---|---|"]
    for _, row in coverage.iterrows():
        lines.append(f"| {row['record']} | {row['r']} | {row['p_cov'] * 100:.1f}% | "
                     f"{row['t_cov'] * 100:.1f}% |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run(load_config())
