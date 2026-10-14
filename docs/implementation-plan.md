# Implementation Plan

Persisted build plan for the pipeline. Companion documents:
`docs/pipeline.md` (design audit + revised stages), `docs/split-rationale.md` (why DS1/DS2).

Status: **pass 1 = stages 00–04** (data → detection → benchmark → segmentation → features).
Stages 05–14 are stubbed, not implemented.

---

## 1. Locked decisions

| Decision | Value |
|---|---|
| Code layout | `pipeline/` numbered stage files + `common.py`; one file per stage |
| Entrypoints | `main.py` (runs every stage in order, one log line each); `run_pipeline.py` (`--from`, `--to`, `--records`, `--n-jobs`) |
| Packaging | uv on server + `requirements.txt` fallback via `uv export` |
| Python pin | `>=3.11,<3.14` (was `>=3.14`; AGENTS.md rationale restored) |
| Train/test split | de Chazal DS1/DS2, patient-disjoint, paced 102/104/107/217 excluded |
| Pass 1 scope | stages 00–04 implemented; 05–14 stubs |
| Delineation | full P-QRS-T (not R-only) |
| Detector baselines | Pan-Tompkins, Hamilton, Elgendi TERMA (via `py-ecg-detectors`) + `wfdb` xqrs, gqrs; **no wqrs** (OS-specific binary) |
| Cuttlefish Algorithm | **cited only, never executed** — rejected alternative in the paper |
| Detection figures | report locally measured SE/+Pr/Err; literature values are for comparison, not a target |
| Memory / notes | persisted to `docs/`, not the memory store (no API key) |

## 2. Pass-1 file layout

```
config.yaml                    single source of truth
main.py                        run stages 01..14 in order, line by line
run_pipeline.py                --from N --to M --records R1,R2 --n-jobs K
pipeline/
  common.py                    config, path safety, atomic writes, cache/manifest, AAMI map, logging
  frft.py                      self-contained Ozaktas digital FrFT
  s01_data_labels.py           load, AAMI map, paced exclude, DS1/DS2 split
  s02_denoise_detect.py        DWT denoise + FrFT + TERMA fusion -> P/QRS/T peaks
  s02b_detector_bench.py       SE/+Pr/Err vs .atr and vs 5 baselines
  s03_segment.py               0.2s/0.4s window, delineation QC
  s04_features.py              20 handcrafted features per beat
  s05_train_prep.py            stub
  s06_cv_train.py              stub
  s07_xai_select.py            stub
  s08_eval.py                  stub
  s09_ablation.py              stub
  s10_stats.py                 stub
  s11_robustness.py            stub
  s12_error_analysis.py        stub
  s13_shap_interpret.py        stub
  s14_deliverables.py          stub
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
| DWT denoise | db4; pseudo-frequency F_a = F_c·F_s/2^a with F_c ≈ 0.7; decompose to scale 9 (0.5 Hz) for baseline drift removal; then reconstruct from detail levels 4–6 + approximation level 6 (QRS band 8–20 Hz); discard details 1–3 (50 Hz+ muscle noise) |
| FrFT | Ozaktas digital computation; α = 0.01 for R enhancement; applied to the baseline-free signal |
| TERMA R | MA_event (W1 ≈ QRS duration) vs threshold = MA_cycle (W2 ≈ heartbeat duration) + γ where γ = β·μ; rectangular pulses → blocks of width W1 → R = argmax in block |
| P / T | zero 30 samples before and 60 after each detected R (0.083 s / 0.166 s); FrFT; MA_peak (W3 ≈ P duration, 100 ± 20 ms) vs MA_wave (W4 ≈ QT, 400 ± 40 ms); assign block to P if within PR interval of nearest R, to T if within RT interval |
| Beat window | 72 samples before / 144 after the R annotation (0.2 s / 0.4 s at 360 Hz) |
| Detection scoring | TP if a detection lies within **30 ms** of an annotation; report SE, +Pr, Err as in Paper 1 |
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
