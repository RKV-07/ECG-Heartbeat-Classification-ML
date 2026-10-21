# Implementation Plan

Persisted build plan for the pipeline. Companion documents:
`docs/pipeline.md` (design audit + revised stages), `docs/split-rationale.md` (why DS1/DS2).

Status: **pass 1 = stages 00–04** (data → detection → benchmark → segmentation → features).
Stages 05–14 are not implemented; each stage file lands with its implementation
in its own commit.

---

## 1. Locked decisions

| Decision | Value |
|---|---|
| Code layout | `pipeline/` numbered stage files + `common.py`; one file per stage |
| Entrypoints | `main.py` (runs every stage in order, one log line each); `run_pipeline.py` (`--from`, `--to`, `--records`, `--n-jobs`) |
| Packaging | uv on server + `requirements.txt` fallback via `uv export` |
| Python pin | `>=3.12,<3.15` (numpy>=2.5 needs 3.12; 3.11 is impossible with the current pin) |
| Train/test split | de Chazal DS1/DS2, patient-disjoint, paced 102/104/107/217 excluded |
| Pass 1 scope | stages 00–04 implemented; 05–14 pending (one commit each) |
| Delineation | full P-QRS-T (not R-only) |
| Detector baselines | Pan-Tompkins, Hamilton, Elgendi TERMA (via `py-ecg-detectors`) + `wfdb` xqrs, gqrs; **no wqrs** (OS-specific binary) |
| Cuttlefish Algorithm | **cited only, never executed** — rejected alternative in the paper |
| Detection figures | report locally measured SE/+Pr/Err; literature values are for comparison, not a target |
| Memory / notes | persisted to `docs/`, not the memory store (no API key) |

## 2. Pass-1 file layout

```
config.yaml                    single source of truth
main.py                        run implemented stages in order, line by line
run_pipeline.py                --from N --to M --records R1,R2 --n-jobs K
pipeline/
  common.py                    config, path safety, atomic writes, cache/manifest, AAMI map, logging
  frft.py                      self-contained Ozaktas digital FrFT
  s01_data_labels.py           load, AAMI map, paced exclude, DS1/DS2 split
  s02_denoise_detect.py        DWT denoise + FrFT + TERMA fusion -> P/QRS/T peaks
  s02b_detector_bench.py       SE/+Pr/Err vs .atr and vs 5 baselines
  s03_segment.py               0.2s/0.4s window, delineation QC
  s04_features.py              20 handcrafted features per beat
  s05…s14_*.py                 added together with each implementation, one commit per stage
requirements.txt               uv export fallback
artifacts/                     cached intermediates (gitignored)
outputs/{reports,figures,models}
```

### Stage contracts (pass 1)

| Stage | Input | Output artifact |
|---|---|---|
| 01 | `mitdb/` | `artifacts/s01/beats.parquet` — record, sample, symbol, aami, split |
| 02 | beats + raw signal | `artifacts/s02/peaks.parquet` — record, kind (R/P/T), sample |
| 02b | peaks + `.atr` | `outputs/reports/detector_benchmark.md` |
| 03 | peaks + raw signal | `artifacts/s03/segments.npz` |
| 04 | segments | `artifacts/s04/features.parquet` |

## 3. Method justification (from the Canva deck)

Two benchmark tables with verdicts; they justify choices the pipeline already makes.

### 3.1 Peak detection — verdict: **Validated**

| Metric | Fusion (FrFT + TERMA, Paper 1) | Traditional SOTA |
|---|---|---|
| QRS accuracy on MIT-BIH | ~99.8–99.9% (literature) | ~99.2–99.7% |
| Multi-peak capability | P, QRS and T simultaneously | QRS primary; P/T secondary heuristics |
| Noise robustness | High (FrFT rotation, α = 0.01) | Moderate |
| Computational complexity | Moderate to high | Very low, O(N) |

Qualification: within traditional ML / signal processing, excluding end-to-end deep
learning segmentation, which remains the true SOTA for compute-heavy classification.
**We report our own measured numbers** in `outputs/reports/detector_benchmark.md`;
the literature figures above are context, not a target.

### 3.2 Feature optimization — verdict: **Validated (switch away from CFA)**

| Criteria | CFA | Classical metaheuristics (PSO, ACO, GWO) | Deterministic model-based (SHAP, XGB importance, BorutaSHAP) |
|---|---|---|---|
| Search mechanism | wrapper local search | wrapper evolutionary search | filter ranking + penalty |
| Speed / scalability | slow, retrain per iteration | slow–moderate | fast, highly scalable |
| Reproducibility | stochastic | stochastic | **deterministic, reproducible** |
| Execution time | hours/days | slow–moderate | seconds–minutes |
| Model training calls | N × M full runs | — | 1–10 runs |
| Explainability | none | low–moderate | **very high, per-patient** |
| Overfitting risk | high | low | very low |

**Cuttlefish Algorithm is cited as the rejected alternative and never executed.** SHAP /
BorutaSHAP stays as stage 07.

## 4. Reference registry

| Tag | Paper | Status |
|---|---|---|
| Paper 1 | Aziz, Ahmed, Alouini, "ECG-based machine-learning algorithms for heartbeat classification", *Scientific Reports* 11:18738 (2021), https://www.nature.com/articles/s41598-021-97118-5 | verified |
| Paper 2 | "Features Optimization for ECG Signals Classification", ResearchGate 329421904, https://www.researchgate.net/publication/329421904_Features_Optimization_for_ECG_Signals_Classification | authors/venue/year to confirm when writing the paper |
| Baseline protocol | de Chazal et al. (2004) DS1/DS2 | verified — see `docs/split-rationale.md` |

## 5. Algorithm specs (grounded in Paper 1)

| Step | Spec |
|---|---|
| DWT denoise | db4; decompose to scale 9 (~0.5 Hz baseline drift); reconstruct from kept details only: D4-D8 (0.7-22.5 Hz), zero the approximation and D1-D3/D9 |
| FrFT | Ozaktas digital computation; α = 0.01 for R enhancement; applied to the baseline-free signal in non-overlapping blocks of `frft.block_samples` = 4096 (whole-record FrFT diffracts ~100 samples and destroys apex alignment) |
| TERMA R | MA_event (W1 ≈ QRS duration) vs threshold = MA_cycle (W2 ≈ heartbeat duration) + γ where γ = β·μ of the enhanced magnitude; rectangular pulses → blocks → R = argmax of the block magnitude; refractory 350 ms with replace-if-larger (tuned on the 8-record dev subset: SE 95.06 / +Pr 95.97 / Err 8.93) |
| P / T | zero 30 samples before and 60 after each detected R (0.083 s / 0.166 s); re-enhance; MA_peak (W3 ≈ P duration) vs MA_wave (W4 ≈ QT) with the same β; assign each block maximum by its nearest R: within pr_max before → P, within rt_max after → T. One P and one T kept per R (larger magnitude wins). MIT-BIH has no P/T annotations → coverage stats only, never SE |
| Beat window | 72 samples before / 144 after the **detected R** (0.2 s / 0.4 s at 360 Hz); each detection matched to the nearest `.atr` annotation within 30 ms (greedy one-to-one) for its label; unmatched detections dropped without a label. s03 anchors on the DETECTED peak - the annotation only labels it (locked 2026-10-13) |
| Detection scoring | TP if a detection lies within **30 ms** of an annotation; report SE, +Pr, Err as in Paper 1 |
| Benchmark fiducial protocol | the 5 library baselines are scored both **raw** and **refined** (butter-3 5-18 Hz filtfilt, argmax \|x\| within ±120 ms of the raw peak); **fusion peaks are used raw** (the fusion argmax is already apex-aligned; refinement hurts it). Raw-only pan/ham/gqrs would be a strawman (their library outputs lag the signal by +14..+26 / −12 samples) |
| AAMI mapping | `N = N L R e j`, `S = A a J S`, `V = V E`, `F = F f`, `Q = / Q` (unchanged from validation) |

## 6. Portability & safety contract (Windows or Linux)

- `pathlib.Path` only; never `/`-join by hand; never call a shell or `os.system`.
- Every path comes from `config.yaml`, resolved against the project root, created on demand.
- `mitdb/` is **read-only**; writes go only to `artifacts/` and `outputs/`.
- Parallelism via `joblib` (spawn) — every stage guarded by `if __name__ == "__main__"`.
- `matplotlib.use("Agg")`; UTF-8 on file I/O; ASCII-only console text (Windows cp1252).
- No `/tmp` literals — use `tempfile`; atomic writes = temp file then `replace`.
- Deterministic seeds from config; a stage fails loudly when data is missing, never silently.

## 7. Dependencies

Pass 1: `pywavelets`, `pyyaml`, `joblib`, `py-ecg-detectors`, plus the existing
numpy / pandas / scipy / scikit-learn / wfdb / matplotlib stack.

Later stages: `lightgbm`, `xgboost`, `shap`, `BorutaShap`, `statsmodels`, `tqdm`.

Licence note: `py-ecg-detectors` is **GPL-3.0** — acceptable for research; revisit only if
the code is ever redistributed.

## 8. Open risks

| Risk | Mitigation |
|---|---|
| `BorutaShAP` is unmaintained and may clash with current numpy/shap | pin at stage 07; fall back to plain SHAP + `boruta` if it breaks |
| `wqrs` needs an OS-specific binary | excluded; use xqrs/gqrs instead |
| TERMA parameters (W1–W4, β) are hit-and-trial in Paper 1 | expose them in `config.yaml` and tune on the detector benchmark |
| P/T detection is materially harder than R (Paper 1 reports SE ~75% for P) | benchmark P/T separately; do not silently merge with R numbers |
| `paper/main.tex` currently deleted in the worktree | out of scope for pass 1; restore separately |

## 9. Verification gate for pass 1

1. `s01` produces DS1 = 51,021 and DS2 = 49,712 beats (published partition reproduced).
2. `s02b` emits a benchmark over all 48 records for fusion + 5 baselines.
3. `s03`/`s04` yield a feature matrix with the 20 expected columns and no NaNs on the smoke set.
4. `uv run python main.py --records 100,101 --to 04` completes end-to-end.
