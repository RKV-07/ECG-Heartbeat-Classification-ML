<div align="center">

# Arrythmia-NP-XAI

ECG arrhythmia classification with FrFT+TERMA peak detection and explainable feature selection.

> *"Measure the detector before trusting the classifier."*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12--3.14-blue)
![Status](https://img.shields.io/badge/Status-pass%201-orange)

</div>

---

## The Problem:

MIT-BIH arrhythmia classification looks solved until the evaluation is audited.

1. **The classes are not close to balanced.** The validation pass measured a worst
   ratio of **50.78:1** against the majority class. A model that predicts `N`
   most of the time still reaches roughly **90% accuracy**.
2. **Random beat-level splits leak patient identity.** On this dataset, the
   measured random-split inflation in balanced accuracy was **0.5631** compared
   with a record-wise split.
3. **The novelty is the detector, but detectors are rarely benchmarked.** A
   fusion claim without SE/+Pr/Err against `.atr` and standard baselines is not
   a result.
4. **Explainability is often added after the model is frozen.** SHAP becomes a
   post-hoc story instead of a feature-selection and audit tool.
5. **Pipelines are hard to resume.** Long ECG preprocessing runs are repeated
   because intermediate artifacts are not versioned or cached.

## The Solution:

```text
MIT-BIH annotations
        |
        v
01 DATA & LABELS -----> AAMI map, paced records removed, DS1/DS2 split
        |
        v
02 DENOISE + DETECT --> DWT + block FrFT + TERMA fusion
        |
        v
02b DETECTOR BENCH ---> SE / +Pr / Err vs .atr and 5 baselines
        |
        v
03 SEGMENT -----------> 72 pre / 144 post samples, QC
        |
        v
04 FEATURES ----------> 20 temporal, morphological, statistical features
        |
        v
05-07 PREP + CV + XAI -> train-only fitting, grouped CV, SHAP selection
        |
        v
08-13 EVAL + AUDIT ---> test once, ablation, statistics, robustness, SHAP
        |
        v
14 DELIVERABLES ------> model card, inference demo, paper tables
```

## Features

### 1. Patient-disjoint evaluation

Stage 01 applies the de Chazal DS1/DS2 record split and removes paced records
per ANSI/AAMI EC57. The split is written into every downstream beat row, so a
later stage cannot silently mix patients.

The local reproduction is locked at **51,021 DS1** and **49,712 DS2** beats.

### 2. Detector-first benchmark

Stage 02b scores the FrFT+TERMA fusion at the paper's 30 ms tolerance and
compares it with Pan-Tompkins, Hamilton, two-average, `xqrs`, and `gqrs`.
Fusion peaks are measured raw after validating that apex refinement hurts the
fusion output; library baselines are reported both raw and refined.

### 3. Cacheable stage contracts

Each stage reads a named artifact and writes one named artifact. `StageIO`
hashes the stage configuration and skips work when the hash still matches:

```python
from pipeline.common import StageIO

io = StageIO("s01", cfg)
if io.fresh:
    return "cached"
```

### 4. Explainable feature selection

The planned XAI stage runs SHAP / BorutaSHAP inside each CV fold and records
selection frequency, rather than explaining a model after the test set has
already been opened.

### 5. Reproducible by default

Seeds, paths, the DS1/DS2 lists, signal parameters, and detector baselines live
in one `config.yaml`. Every command runs through `uv`.

## Quickstart

```bash
cd Arrythmia-NP-XAI
uv sync --group dev
uv run pytest -m "not integration" -v
```

Place the PhysioNet MIT-BIH checkout at `mitdb/` (it is gitignored and not
downloaded by the pipeline). Then run the verified stage:

```bash
uv run python -m pipeline.s01_data_labels
```

## CLI Usage

Current entrypoint for the implemented stage:

```bash
uv run python -m pipeline.s01_data_labels
```

Run the implemented stages in order with either entrypoint:

```bash
uv run python main.py                                  # all implemented stages
uv run python run_pipeline.py --from 02 --to 04 --records 100,101
```

Stage modules also work standalone (`uv run python pipeline/s02_denoise_detect.py`).

## Project Structure

```text
Arrythmia-NP-XAI/
├── pipeline/                 # source root: numbered stage modules
│   ├── common.py             # config, cache, IO, signal helpers
│   ├── frft.py               # unitary discrete FrFT
│   ├── s01_data_labels.py    # verified labels + DS1/DS2 split
│   ├── s02_denoise_detect.py # DWT + FrFT + TERMA detection
│   ├── s02b_detector_bench.py# fusion vs 5 baselines, raw/refined
│   ├── s03_segment.py        # detected-R anchoring + edge QC
│   └── s04_features.py       # 20-feature per-beat matrix
├── tests/                    # unit tests; integration tests are marked
├── docs/                     # architecture, plan, split rationale, reports
├── examples/                 # runnable smoke commands
├── reports/                  # generated validation report and figures
├── .github/workflows/        # lint + test CI
├── config.yaml               # single source of truth
├── AGENTS.md                 # project contract and session handoff
├── pyproject.toml            # dependencies, pytest, ruff
├── README.md
└── LICENSE
```

## Stage Status

| Stage | Scope | Status | Artifact |
|---|---|---|---|
| 01 | AAMI labels, paced exclusion, DS1/DS2 | **Verified** | `artifacts/s01/beats.parquet` |
| 02 | DWT + FrFT + TERMA detection | **Verified** | `artifacts/s02/peaks.parquet` |
| 02b | Detector benchmark vs 5 baselines | **Verified** | `reports/detector_benchmark.md` |
| 03 | Beat segmentation and QC | **Verified** | `artifacts/s03/segments.npz` |
| 04 | 20-feature per-beat matrix | **Verified** | `artifacts/s04/features.parquet` |
| 05-14 | Prep, CV, XAI, eval, audit, deliverables | Not implemented | reports and models |

AAMI superclass mapping used throughout:

| AAMI class | MIT-BIH symbols |
|---|---|
| N | `N`, `L`, `R`, `e`, `j` |
| S | `A`, `a`, `J`, `S` |
| V | `V`, `E` |
| F | `F`, `f` |
| Q | `/`, `Q` |

## Roadmap

- [x] Pre-preprocessing data validation report
- [x] AAMI mapping and DS1/DS2 split (stage 01)
- [x] Unit tests, CI, architecture doc, examples
- [x] Detector port and full 48-record benchmark (stages 02, 02b)
- [x] Segmentation and 20-feature matrix (stages 03, 04)
- [ ] Train prep, grouped CV, in-fold XAI selection (stages 05-07)
- [ ] Test-set evaluation, ablation, statistics, robustness (stages 08-12)
- [ ] Error analysis, SHAP interpretation, deliverables (stages 13, 14)
- [ ] Restore and fill `paper/main.tex`

## Contributing

Read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the system design and
[`AGENTS.md`](AGENTS.md) for the project contract, current state, and verification
gate. Run the non-integration test suite and `ruff` before opening a change.

## License

MIT. See [`LICENSE`](LICENSE).

Note: `py-ecg-detectors` is GPL-3.0. It is used as a research dependency; revisit
redistribution if the project is packaged as a product.
