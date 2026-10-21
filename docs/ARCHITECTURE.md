# Architecture

System design for the MIT-BIH arrhythmia pipeline. Companion docs:
[`pipeline.md`](pipeline.md) (stage audit and full 00-14 design),
[`implementation-plan.md`](implementation-plan.md) (locked decisions and stage
contracts), and [`split-rationale.md`](split-rationale.md) (DS1/DS2 proof).

Status: pass 1 complete (stages 01-04 + 02b), verified and cached on the full
48-record run. Stages 05-14 are planned, not implemented; each lands in its own
commit.

## 1. Design Philosophy

1. **Split first, patient-disjoint.** Stage 01 decides the de Chazal DS1/DS2
   partition and paced-record exclusions. Every downstream artifact carries the
   split label, so leakage cannot be introduced silently later.
2. **The detector is the novelty gate.** Stage 02b scores the FrFT+TERMA fusion
   against `.atr` and five library baselines before any classifier is trained.
3. **Stage contracts, not implicit state.** Each stage reads a named artifact
   and writes one named artifact. A stage fails loudly when input is missing.
4. **Cache by config hash.** `StageIO` skips a stage when the stage name and
   config hash still match. `runtime.force` reruns regardless.
5. **Claims are measured, not borrowed.** Detection figures are our own
   SE/+Pr/Err at 30 ms tolerance; literature values are context only.
6. **One source root.** `pipeline/` is the source package. The root holds only
   thin entrypoints and project metadata.

## 2. System Flow

```mermaid
flowchart LR
    CFG["config.yaml<br/>seeds · paths · split"] --> S01

    subgraph built["Built and verified"]
        S01["01 DATA & LABELS<br/>AAMI map · paced exclusion<br/>DS1/DS2 split"]
        S02["02 DENOISE + DETECT<br/>DWT · FrFT · TERMA fusion"] --> S02B["02b DETECTOR BENCH<br/>SE / +Pr / Err vs .atr<br/>5 baselines"] --> S03["03 SEGMENT<br/>72 / 144 sample windows<br/>delineation QC"] --> S04["04 FEATURES<br/>20 per-beat features"]
    end

    subgraph planned["Planned"]
        S05["05 TRAIN PREP<br/>fit on train only"]
        S06["06 CV TRAIN<br/>grouped by record"]
        S07["07 XAI SELECT<br/>SHAP / BorutaSHAP"]
        S08["08 EVAL<br/>test once"]
        S09["09-13<br/>ablation · stats · robustness<br/>error analysis · SHAP"]
        S14["14 DELIVERABLES<br/>model card · demo · tables"]
    end

    S01 --> S02 --> S02B --> S03 --> S04 --> S05 --> S06 --> S07 --> S08
    S08 --> S09 --> S14
```

## 3. Stage Contracts

| Stage | Input | Output artifact | Status |
|---|---|---|---|
| 01 | `mitdb/` annotations | `artifacts/s01/beats.parquet` | verified: 100,733 beats, DS1 51,021 / DS2 49,712 |
| 02 | beats + raw signal | `artifacts/s02/peaks.parquet` | verified: R=109,017, P=61,156, T=96,410 |
| 02b | peaks + `.atr` | `reports/detector_benchmark.md` | verified: full 48-record benchmark |
| 03 | peaks + raw signal | `artifacts/s03/segments.npz` | verified: 92,587 segments |
| 04 | segments | `artifacts/s04/features.parquet` | verified: 92,499 beats x 20 features, 0 NaN |
| 05-14 | stage artifacts | reports, figures, models | planned |

## 4. Data and Reproducibility

- `mitdb/` is a read-only local checkout and is gitignored.
- Writes go only to `artifacts/` (intermediate cache) and `outputs/`
  (deliverables). Tracked report copies live under `reports/`.
- Atomic writes use a temporary file followed by `replace`.
- Paths are `pathlib.Path` values resolved from `config.yaml`.
- Parallelism uses `joblib`; every stage is guarded by `if __name__ == "__main__"`.
- The supported Python range is 3.12-3.14. All commands run through `uv`.

## 5. Repository Layout

```
Arrythmia-NP-XAI/
├── pipeline/          # source root: numbered stages + common.py + frft.py
├── tests/             # unit tests for implemented modules; integration marked
├── docs/              # architecture, implementation plan, split rationale
├── examples/          # runnable smoke commands
├── reports/           # generated validation report and figures
├── .github/           # CI workflow and issue template
├── config.yaml        # single source of truth
├── AGENTS.md          # project contract and session handoff
├── pyproject.toml     # dependencies, pytest, ruff
├── README.md
└── LICENSE
```

`data_validation.py` remains a flat legacy script by decision. New pipeline code
lives in `pipeline/`.

## 6. Current State

- Implemented: `pipeline/common.py`, `pipeline/frft.py`,
  `pipeline/s01_data_labels.py`, `pipeline/s02_denoise_detect.py`,
  `pipeline/s02b_detector_bench.py`, `pipeline/s03_segment.py`,
  `pipeline/s04_features.py`, plus `main.py`, `run_pipeline.py`,
  `requirements.txt`.
- Tests: `tests/test_common.py`, `tests/test_frft.py`,
  `tests/test_s01_data_labels.py`, `tests/test_data_validation.py`,
  `tests/test_s02_denoise_detect.py`, `tests/test_s02b_detector_bench.py`,
  `tests/test_s03_s04.py`.
- Next: stages 05-14, added one stage per commit (train prep first).
- Not yet built: stages 05-14.
