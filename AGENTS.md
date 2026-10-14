# AGENTS.md

## Project state

Research repo: ECG arrhythmia classification on MIT-BIH. Data validation is done
(`data_validation.py`). The real pipeline is **in progress — pass 1 (stages 00–04)**.

Two git-tracked docs now define the work; read them before touching code:

- `docs/implementation-plan.md` — locked decisions, pass-1 file layout, stage
  contracts, paper-grounded algorithm specs, reference registry, open risks.
- `docs/split-rationale.md` — why the 50:50 DS1/DS2 split, with proof computed
  from local data (published Table 2 reproduced beat-for-beat).
- `docs/pipeline.md` — audit of the original 6-stage diagram (9 PASS / 9 PARTIAL /
  11 FAIL) and the revised stages 00–14, with mermaid source.

`paper/main.tex` is **currently deleted in the worktree** (git shows `D`). Restore
it separately; it is out of scope for pass 1.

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

## Pipeline package (`pipeline/`) — pass 1

Planned stages 01–14 (`s01_…` … `s14_…`), plus `common.py` (config, cache, IO,
guards) and `frft.py`. Entrypoints will be `main.py` (all stages in order) and
`run_pipeline.py` (`--from/--to/--records/--n-jobs`).

**Built and working:**

| File | State |
|---|---|
| `config.yaml` | single source of truth: seeds, paths, DS1/DS2 lists, paced exclusions, DWT/FrFT/TERMA params, beat window, baselines |
| `pipeline/common.py` | `load_config`, `resolve_records`, `split_records`, `aami_map`, `StageIO` (hash-keyed cache + atomic writes), `read_lead`, `read_annotations`, `parallel` |
| `pipeline/frft.py` | Ozaktas/Almeida 3-step chirp FrFT. Self-test passes; fast path matches the O(N²) direct kernel to ~1e-11 (1e-9 at order 0.01) |
| `pipeline/s01_data_labels.py` | **verified**: 100,733 beats, DS1=51,021, DS2=49,712, paced 102/104/107/217 excluded, per-class table matches published Table 2 |

**Not yet built:** `s02_denoise_detect.py`, `s02b_detector_bench.py`,
`s03_segment.py`, `s04_features.py`, stubs `s05`–`s14`, `main.py`,
`run_pipeline.py`, `requirements.txt`. `.gitignore` does not yet ignore
`artifacts/`.

### CRITICAL invocation gotcha

`python pipeline/s01_data_labels.py` **fails** with
`ModuleNotFoundError: No module named 'pipeline'` — running a file by path puts
`pipeline/` (not the repo root) on `sys.path`, so `from pipeline.common import …`
cannot resolve.

Use the module form from the repo root:

```
uv run python -m pipeline.s01_data_labels
```

Next session must fix this properly — pick one and apply it consistently:
(a) a `sys.path` bootstrap at the top of each stage module, or
(b) require `-m` everywhere and document it, or
(c) make `pipeline` an installed package. `pipeline/frft.py` is unaffected (it
imports nothing from the package) and runs either way.

### Cache

`StageIO` writes `artifacts/<stage>/meta.json` holding a hash of the stage name +
config. If the hash still matches, the stage reports `io.fresh` and skips work.
`cfg["runtime"]["force"]` reruns regardless. Writes are atomic (temp file +
`replace`) and `mitdb/` is read-only — never write into it.

## Decisions that carry forward

- Split: **de Chazal DS1/DS2**, patient-disjoint, paced records excluded per
  ANSI/AAMI EC57. DS2 is opened once, at evaluation. See `docs/split-rationale.md`.
- AAMI EC57 beat mapping: `N={N,L,R,e,j}`, `S={A,a,J,S}`, `V={V,E}`,
  `F={F,f}`, `Q={/,Q}`. Mirrored in `config.yaml` under `aami`.
- Score with balanced accuracy and macro-F1 only — plain accuracy is ~90% for a
  majority-class-only predictor, so it is meaningless here.
- `rr_next` is structural leakage (unavailable at beat-time inference).
- Detector baselines: Pan-Tompkins, Hamilton, Elgendi TERMA via
  `py-ecg-detectors` (`pan_tompkins_detector`, `hamilton_detector`,
  `two_average_detector`) plus `wfdb` `xqrs`/`gqrs`. **No `wqrs`** — it needs an
  OS-specific binary.
- Cuttlefish Algorithm (Paper 2, ResearchGate 329421904) is **cited as the
  rejected alternative and never executed**. SHAP/BorutaSHAP is the method.
- Detection figures are our own measured SE/+Pr/Err (30 ms TP tolerance);
  literature values are for comparison, never a target.
- Delineation is full P-QRS-T, not R-only.

## Reference papers

| Tag | Paper |
|---|---|
| Paper 1 | Aziz, Ahmed, Alouini, "ECG-based machine-learning algorithms for heartbeat classification", Sci Rep 11:18738 (2021) |
| Paper 2 | "Features Optimization for ECG Signals Classification", ResearchGate 329421904 (authors/venue to confirm at paper-writing time) |
| Protocol | de Chazal et al. (2004) DS1/DS2 |

## Next session — remaining pass-1 work

1. Fix the `-m` invocation issue above.
2. `s02_denoise_detect.py` — DWT (db4, scale-9 baseline, details 4–6 + approx 6),
   FrFT α=0.01, TERMA two-moving-average blocks, full P-QRS-T. Specs are in
   `docs/implementation-plan.md` §5; TERMA W1–W4/β are hit-and-trial and live in
   `config.yaml`, so tune them against the benchmark.
3. `s02b_detector_bench.py` — SE/+Pr/Err vs `.atr` and vs the 5 baselines.
4. `s03_segment.py`, `s04_features.py` (reuse the 20-feature logic in
   `data_validation.py:build_features`).
5. Stubs s05–s14, `main.py`, `run_pipeline.py`, `requirements.txt`.
6. Update `.gitignore` (add `artifacts/`), `README.md` (both run modes), and
   this file once the invocation is settled.

Verification gate for pass 1 (item 1 already passed):
`DS1=51,021 / DS2=49,712` · benchmark over all 48 records · feature matrix with
20 columns and no NaNs · end-to-end run on records 100,101.

## Data (`mitdb/` — local only, gitignored)

- Complete PhysioNet MIT-BIH checkout (~90 MB), ignored at `.gitignore:220`.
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
