# AGENTS.md

## Project state

Research repo: ECG arrhythmia classification on MIT-BIH. Data validation is done
(`data_validation.py`). **Pass 1 (stages 01–04 + 02b) is implemented, verified
end-to-end, and cached on the full 48-record run.** Stages 05–14 are not
implemented yet; each stage file is added with its implementation in its own
commit (no placeholder stubs in git).

Three git-tracked docs define the work; read them before touching code:

- `docs/implementation-plan.md` — locked decisions, pass-1 file layout, stage
  contracts, paper-grounded algorithm specs, reference registry, open risks.
- `docs/split-rationale.md` — why the 50:50 DS1/DS2 split, with proof computed
  from local data (published Table 2 reproduced beat-for-beat).
- `docs/pipeline.md` — audit of the original 6-stage diagram (9 PASS / 9 PARTIAL /
  11 FAIL) and the revised stages 00–14, with mermaid source.

`paper/main.tex` is **currently deleted in the worktree** (git shows `D`). Restore
it separately; it is out of scope for pass 1.

Repository scaffolding: `tests/` (47 unit tests green), `docs/ARCHITECTURE.md`,
`examples/`, `.github/` CI, `LICENSE`, `requirements.txt` (uv export fallback),
`main.py` + `run_pipeline.py` entrypoints, `pipeline/__init__.py`.

## Repository layout (top level)

| Path | Role |
|---|---|
| `pipeline/` | **source root**: numbered stage modules, `common.py`, `frft.py` |
| `tests/` | unit tests for implemented modules; integration tests are marked |
| `docs/` | architecture, implementation plan, split rationale, generated reports |
| `examples/` | runnable smoke commands and honest expected output |
| `reports/` | generated validation report and figures |
| `.github/` | CI workflow and issue template |
| `config.yaml` | single source of truth for paths, seeds, split, signal params |
| `data_validation.py` | legacy flat validation script, kept intentionally |
| `AGENTS.md` | project contract, decisions, and session handoff |

`pipeline/` and `src/` are alternatives; this repo uses `pipeline/`. Do not create
a second source tree.

## Toolchain (uv)

- Run everything with `uv run python ...`, never system pip/python.
- `requires-python = ">=3.12,<3.15"`. numpy>=2.5.3 needs >=3.12, so 3.11 is
  impossible with the current pin; 3.12–3.14 is the real support window.
- `pyproject.toml` carries a `[tool.uv]` override that drops `nvidia-nccl-cu13`
  (xgboost pulls it on Linux, ~300 MB of GPU runtime we do not use). Keep it.
- `py-ecg-detectors` is **GPL-3.0**. Fine for research; revisit only if the code
  is ever redistributed.
- All of these are installed and import-verified: numpy, pandas, scipy,
  scikit-learn, wfdb, matplotlib, pyyaml, pywavelets, pyarrow, joblib,
  py-ecg-detectors, lightgbm, xgboost, shap, BorutaShap, statsmodels, tqdm.

## Commands

| Task | Command |
|---|---|
| Install dev environment | `uv sync --group dev` |
| Stage 01 | `uv run python -m pipeline.s01_data_labels` |
| Unit tests | `uv run pytest -m "not integration" -v` |
| Integration tests (needs `mitdb/`) | `uv run pytest -m integration -v` |
| Lint | `uv run ruff check pipeline tests` |
| Whitespace check | `git diff --check` |

CI runs the unit tests and lint on Ubuntu and Windows with Python 3.12 and 3.14.

## Pipeline package (`pipeline/`) — pass 1

Planned stages 01–14 (`s01_…` … `s14_…`), plus `common.py` (config, cache, IO,
guards) and `frft.py`. Entrypoints will be `main.py` (all stages in order) and
`run_pipeline.py` (`--from/--to/--records/--n-jobs`).

**Built and working (all cached on the full 48-record run):**

| File | State |
|---|---|
| `config.yaml` | single source of truth: seeds, paths, DS1/DS2 lists, paced exclusions, DWT/FrFT/TERMA params (tuned), `frft.block_samples: 4096`, `refine:` band section, beat window, baselines |
| `pipeline/common.py` | `load_config`, `resolve_records`, `split_records`, `aami_map`, `StageIO` (hash-keyed cache + atomic writes), `read_lead` (**MLII by sig_name**, fallback `lead_channel`), `read_annotations`, `snap_apex` (refinement helper), `parallel` |
| `pipeline/frft.py` | Ozaktas/Almeida 3-step chirp FrFT. Self-test passes; fast path matches the O(N²) direct kernel to ~1e-11 (1e-9 at order 0.01). **Unitary convention** (0→identity, 1→fft/√N, 2→parity, 3→ifft·√N, 4→identity) |
| `pipeline/s01_data_labels.py` | **verified**: 100,733 beats, DS1=51,021, DS2=49,712, paced 102/104/107/217 excluded, per-class table matches published Table 2 |
| `pipeline/s02_denoise_detect.py` | **verified** vs recorded proto2 numbers (dev-8 pooled SE 95.06 / +Pr 95.97 / Err 8.93 vs recorded 95.04/95.95/8.97). DWT db4 → D4–D8 only; block FrFT α=0.01 B=4096; TERMA R (replace-if-larger refractory); P/T via blank 83/167 ms → re-enhance → MA(W3=80)/MA(W4=400) + nearest-R assignment. Output `artifacts/s02/peaks.parquet` (R=109,017, P=61,156, T=96,410) |
| `pipeline/s02b_detector_bench.py` | **verified**: full-48 bench, fusion raw + 5 baselines raw/refined, 30 ms greedy, P/T coverage table. Report in `outputs/reports/detector_benchmark.md` + copy at `docs/reports/detector_benchmark.md`; per-row parquet in `artifacts/s02b/` |
| `pipeline/s03_segment.py` | **verified**: anchors on DETECTED R (raw fusion samples), matched to `.atr` within 30 ms, unmatched dropped, paced records skipped, 72/144 windows, full-window + `qc_max_drop_ms` edge QC, `has_p`/`has_t` flags. Output `artifacts/s03/segments.npz` (92,587 segments) |
| `pipeline/s04_features.py` | **verified**: 20-feature port of `data_validation.py:build_features`, per-record first/last beat dropped → 92,499 rows, 20 cols, **0 NaN** |
| `pipeline/s05…s14_*.py` | not yet created; implemented and committed one stage at a time. `main.py` discovers stages by globbing `pipeline/s*.py`, so the chain grows as files land (currently 01, 02, 02b, 03, 04) |
| `main.py`, `run_pipeline.py` | entrypoints: all stages in order; `--from/--to/--records/--n-jobs/--force` |
| `requirements.txt` | uv export fallback (`uv export --format requirements-txt --no-hashes --no-emit-project`) |

The lost `/tmp/opencode/proto2.py`/`diag.py` scratch was **re-derived from
`docs/implementation-plan.md` §5** and its recorded numbers reproduced (see
s02 row). The scratch is no longer needed; the stage is the source of truth.

### Invocation

Every stage module carries a `sys.path` bootstrap (repo root), so both forms
work: `uv run python -m pipeline.s01_data_labels` **and**
`uv run python pipeline/s01_data_labels.py`. Entrypoints:
`uv run python main.py` / `uv run python run_pipeline.py --from 02 --to 04
--records 100,101`.

### Cache

`StageIO` writes `artifacts/<stage>/meta.json` holding a hash of the stage name +
config. If the hash still matches, the stage reports `io.fresh` and skips work.
`cfg["runtime"]["force"]` reruns regardless. Writes are atomic (temp file +
`replace`) and `mitdb/` is read-only — never write into it.

## Detector benchmark findings (2026-10-13)

Diagnosed on 8-record dev subset {100,101,105,108,114,200,208,215}, MLII leads,
SE/+Pr/Err at 30 ms TP tolerance (greedy one-to-one, 11 samples @360 Hz).

**Baseline low scores were NOT a scoring bug.** `score()` verified correct
(xqrs med-lag 0 scores as expected). Root cause: library outputs are not
signal-domain argmax —

| Detector | Library output domain | Median lag vs ann |
|---|---|---|
| `pan_tompkins_detector` | MWA peaks (no backtrack to ECG) | +14…+26 samples |
| `hamilton_detector` | peaks of MA(\|diff\|) | +12…+19 |
| `two_average_detector` | argmax on filtered ECG (mostly OK) | +3 clean, +26…+29 noisy |
| `wfdb gqrs_detect` | early bias | −12…−13 |
| `wfdb XQRS` | exact | 0 |

Scoring pan/ham/gqrs raw at 30 ms is a **strawman** (literature ~99%, we'd
report ~5–8%). Fix = uniform fiducial refinement, see decisions below.

**Paper 1 confirms the 30 ms tolerance** (fetched from nature.com, Sci Rep
11:18738): "If a peak is detected within the 30 ms interval of the annotated
peak, it is defined as TP." Plan-locked, unchanged.

**Fiducial refinement band chosen empirically** over all 44 used records
(annotation → zero-phase-band apex, fraction within 30 ms = ceiling for any
refined detector):

| Band (butter3, filtfilt) | Ceiling |
|---|---|
| **5–18 Hz** | **97.79%** |
| 8–20 Hz | 95.25% |
| 10–30 Hz | 93.69% |
| 16–40 Hz | 93.53% |

Worst 5–18 ceilings: 208 (71%), 108 (84%), 119 (86%), 111 (89%) — noisy records,
their ceiling is physical, not fixable. Snap window ±120 ms; min RR over used
records = 90 samples (250 ms, record 203), so safe.

**Record 114 lead bug:** `lead_channel: 0` = V5 there; MLII is ch1. Only
non-paced affected record (102/104 also non-MLII ch0 but paced-excluded).
On 114 MLII: ann→apex med 0, 100% within 11. Fusion on 114: SE 64% (V5) →
**100% (MLII)** — explains 114 being the worst record. Lead patterns over 48
records: (MLII,V1)×40, (MLII,V5)×2, (MLII,V2)×2, (MLII,V4)×1,
(V5,V2)×2 [102,104 paced], **(V5,MLII)×1 [114]**.

**TERMA tuning after lead fix** (8-record subset, block FrFT B=4096):

- Best Err: **β=0.5, W1=140 ms, W2=400 ms, refr=350 ms → SE 95.04 / +Pr 95.95 /
  Err 8.97** (raw fusion peaks)
- Best SE: β=0.4, W1=140, W2=400, refr=280 → SE 95.54 / +Pr 93.97 / Err 10.59
- Pre-fix config (β=0.30, W1=100, refr=200) was SE 91.74 / +Pr 61.8 / Err 64.9
- Caution: refr=350 ms > min RR 250 ms — checked 2026-10-20 in the full-48 bench
  (see full-48 section: 203 SE 78.49, damage is block-merging in SVT runs).
- W2 trade-off at β=0.6/refr=300: W2 400→500→600 = SE 87.2→89.6→90.4; but
  joint sweep with new leads favors W2=400 at the β=0.4–0.5 optima.

**Refinement HURTS fusion** (raw 95.04/95.95/8.97 vs refined 91.97/92.84/15.12)
— fusion argmax is already apex-aligned. **Do not refine fusion peaks.**

**Baselines raw → refined** (same subset): pan 7.8→91.1 SE, ham 4.9→89.8,
two_avg 21.4→93.3, gqrs 4.0→94.1, xqrs 89.0→92.9. Refinement lifts every
library baseline into the literature-comparable range.

**FrFT granularity is mandatory:** whole-record α=0.01 → SE 3.05 (stationary-
phase mixing ∝ √(N·tanφ)≈100 samples); block B=4096 → SE ~91.7 at old params,
95.0 at tuned. `frft.block_samples: 4096` is in `config.yaml` now.

**Record 108** (noisy): pan over-detects 2293 vs 1763 refs; ham 2055; xqrs 1930;
two_avg 1805; gqrs 1761; fusion 1799.

**MIT-BIH has NO P/T annotations** (symbol set lacks p/t) → P/T reported only as
coverage stats, never SE.

Detector APIs: `from ecgdetectors import Detectors`; `from wfdb import
processing as wp`; `wp.XQRS(sig=..., fs=...); x.detect(); xq.qrs_inds`
(`.detect()` returns None); `wp.gqrs_detect(sig=..., fs=FS)`. **No `wqrs`** —
OS-specific binary.

## Full-48 benchmark results (2026-10-20)

Mean over 48 records (incl. the 4 paced ones, locked scope), 30 ms greedy:

| detector | mode | SE | +Pr | Err |
|---|---|---|---|---|
| fusion | raw | 87.74 | 87.89 | 24.73 |
| fusion | refined | 93.19 | 93.29 | 13.83 |
| gqrs | raw | 1.28 | 1.28 | 198.14 |
| gqrs | refined | 96.80 | 96.16 | 7.11 |
| hamilton | refined | 94.81 | 95.11 | 10.30 |
| pan_tompkins | refined | 94.82 | 94.47 | 11.08 |
| two_average | refined | 94.89 | 93.44 | 12.16 |
| xqrs | raw | 94.12 | 94.21 | 11.83 |
| xqrs | refined | 95.84 | 95.86 | 8.38 |

- Fusion worst records: 107/104/217 (paced, in the 48-record bench by choice),
  118/228/231 (pacing-affected / wide-QRS morphology where the snap rescues
  localization), then the noisy set 108/222/112/231/203.
- Record 114 = **100% SE after the MLII-by-sig_name fix** (was 64%).
- **Observation that challenges a locked decision:** on the full 48, refined
  fusion (93.19) beats raw fusion (87.74) — the opposite of the 8-record dev
  finding (95.04 → 91.97). The raw-only rule stands for now (s03 anchors on
  raw fusion and clean records are apex-perfect); re-examine with per-record
  evidence at paper time.
- Record 203 @ refr=350: SE 78.49 (+Pr 91.80). Lower refr helps a little
  (280 → SE 81.31) but the damage is TERMA block-merging during SVT runs, not
  just the refractory > min-RR overflow. Documented as a fusion limitation.
- P/T coverage mean: sensible range across records (P 34.7–99.8%, T ~81–99.7%
  of R detections; P/T are coverage-only, no annotations exist).

## Decisions that carry forward

- Split: **de Chazal DS1/DS2**, patient-disjoint, paced records excluded per
  ANSI/AAMI EC57. DS2 is opened once, at evaluation. See `docs/split-rationale.md`.
- AAMI EC57 beat mapping: `N={N,L,R,e,j}`, `S={A,a,J,S}`, `V={V,E}`,
  `F={F,f}`, `Q={/,Q}`. Mirrored in `config.yaml` under `aami`.
- Score with balanced accuracy and macro-F1 only — plain accuracy is ~90% for a
  majority-class-only predictor, so it is meaningless here.
- `rr_next` is structural leakage (unavailable at beat-time inference).
- Detector baselines: Pan-Tompkins, Hamilton, Elgendi TERMA via
  `py-ecg-detectors` plus `wfdb` `xqrs`/`gqrs`. No `wqrs`.
- Cuttlefish Algorithm (Paper 2, ResearchGate 329421904) is **cited as the
  rejected alternative and never executed**. SHAP/BorutaShAP is the method.
- Detection figures are our own measured SE/+Pr/Err (30 ms TP tolerance);
  literature values are for comparison, never a target.
- Delineation is full P-QRS-T, not R-only.
- **s03 anchors on DETECTED R peaks** (locked 2026-10-13). Each s02 detection is
  matched to the nearest `.atr` annotation within 30 ms; unmatched detections are
  dropped (no label). Detector is load-bearing end-to-end (Paper 1 style).
  Plan §5 wording corrected (2026-10-20); s03 contract input = "peaks".
- **Benchmark fiducial protocol (documented in `s02b` report + plan §5):** the 5
  library baselines are scored both raw and refined (butter3, 5–18 Hz, filtfilt,
  argmax |·| within ±120 ms); fusion peaks are used **raw**. See the full-48
  section for the refined-fusion observation that may reopen this at paper time.
- **`read_lead` selects MLII by `sig_name`** (fallback to `lead_channel`).
  Done 2026-10-20; record 114 = 100% SE since.
- `aami_map(cfg)` returns a tuple `(sym2class dict, class order list)`.
- 20 features (`data_validation.py:41`): rr_prev, rr_next, rr_ratio, qrs_width,
  r_amp, p2p, max_upslope, max_downslope, energy, zcr, mean_amp, std_amp,
  skewness, kurtosis, qrs_area, t_amp, pre_mean, rel_r_amp, crest, diff_energy.
  Window PRE=72, POST=144 samples @360 Hz.
- DWT keep-rule: wavedec db4 level 9, keep details k where
  `k in detail_levels` or `approx_level < k < baseline_level` → D4–D8; zero
  A9 and D1–D3 → 0.7–22.5 Hz.

## Next session — pass 2

Pass 1 is closed: all 10 gate items verified 2026-10-20 (ruff clean, 47 unit
tests green, `git diff --check` clean, DS1=51,021/DS2=49,712, full-48 benchmark,
92,499×20 NaN-free features, `--records 100,101` e2e). Remaining:

1. **2nd ai commit** — stage and commit the pass-1 implementation (do not commit
   `artifacts/`, `outputs/`, `mitdb/`; `paper/main.tex` stays deleted for now).
2. Restore `paper/main.tex` from git (`git checkout HEAD -- paper/`) at the
   start of paper work.
3. Pass 2 planning: stages 05–08 first (s05 train prep → s06 CV training →
   s07 SHAP/BorutaShap selection → s08 DS2 evaluation). Score with balanced
   accuracy + macro-F1; drop `rr_next` for the deployed feature set (leakage).
4. Re-examine the fusion raw-vs-refined question (see full-48 section) with
   per-record evidence before locking the paper's detector protocol.
5. Optional cloud-server notes in `docs/ARCHITECTURE.md` (uv sync, main.py).

Verification gate (rerun after any change):

- `uv run ruff check pipeline tests`
- `uv run pytest -m "not integration" -v`
- `git diff --check`
- `DS1=51,021 / DS2=49,712`
- benchmark over all 48 records
- feature matrix with 20 columns and no NaNs
- end-to-end run on records 100,101

## Reference papers

| Tag | Paper |
|---|---|
| Paper 1 | Aziz, Ahmed, Alouini, "ECG-based machine-learning algorithms for heartbeat classification", Sci Rep 11:18738 (2021) |
| Paper 2 | "Features Optimization for ECG Signals Classification", ResearchGate 329421904 (authors/venue to confirm at paper-writing time) |
| Protocol | de Chazal et al. (2004) DS1/DS2 |

## Data (`mitdb/` — local only, gitignored)

- Complete PhysioNet MIT-BIH checkout (~90 MB), ignored by `.gitignore`.
  Never commit it; do not re-download if present.
- WFDB format: `<rec>.hea`, `<rec>.dat` (format 212, 2 leads, usually MLII + V1),
  `<rec>.atr`. 360 Hz, 650000 samples/record. 48 records in `mitdb/RECORDS`.
  Read with `wfdb`, never raw binary parsing.
- `mitdb/x_mitdb/` is the "excluded beats" subset — a different record set, not
  duplicates. `mitdb/package.json` is PhysioNet's bundled docs, not project
  tooling.

## Code style

- Comments: only section tags at the top of a block, mapped to the checklist,
  e.g. `# null checks (8-12)` — no inline narration.
- Prefer vectorized pandas/numpy/sklearn over verbose loops; don't invent
  abstraction layers for one-off research scripts.
- `data_validation.py` stays a single flat script. The pipeline is the one place
  that is deliberately modular (14 stages, cacheable, resumable on a server).
- Windows/Linux portability is required: `pathlib` only, no shell calls,
  `__main__` guards, Agg backend, ASCII-only console output.
