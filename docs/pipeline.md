# Pipeline Design — Pass/Fail Audit & Revised Stages

Source diagram audited: the 6-stage research skeleton (01 Signal Acquisition & Preprocessing →
02 P-QRS-T Delineation → 03 Multi-Domain Feature Engineering → 04 Explainable Feature Selection →
05 Arrhythmia Classification → 06 Evaluation & Interpretability).

## Verdict

The diagram is a **sound research skeleton but not yet publication/industry-grade**. It's
essentially the reference paper's recipe (DWT → FrFT/TERMA → features → tree ensemble → SHAP).
Three structural problems sink it with reviewers:

1. **Split is at stage 04** — every data-dependent step (scaling, SMOTE, variance/correlation
   pruning, BorutaSHAP) must live *inside* the split, and the split must be
   **record-wise/patient-disjoint**, decided in validation.
2. **No peak-detection benchmark or ablation** — the novelty is the detector, but the diagram
   never scores the detector against ground truth (`.atr`) or against Pan-Tompkins. Novelty claim
   with no detection metric = auto-reject.
3. **No test set, no imbalance handling, no statistical protocol** — train/val only, accuracy
   listed as primary metric (validation already proved it's meaningless at ~90%), no
   SMOTE/class-weight block despite the 1:10 imbalance finding, no ablation, no significance
   testing.

## Pass/Fail Table (complete, per node + missing blocks)

| # | Block / Edge | Verdict | Issue | Required fix |
|---|---|---|---|---|
| 1 | Raw ECG Signal | **PASS** | wfdb/MIT-BIH, 48 recs inventoried | — |
| 2 | DWT Denoising | **PARTIAL** | No wavelet, level, threshold rule, or baseline/powerline handling specified | Fix `db4`, level, soft/hard threshold; state it's per-signal (no fit → no leakage) |
| 3 | FrFT Domain Transformation | **PARTIAL** | Ambiguous: sits in preprocessing but is half the fusion novelty; order vs. DWT unstated | Rename to "FrFT fractional-domain projection"; add explicit **Fusion** node = f(DWT, FrFT, TERMA) with the combining rule |
| 4 | TERMA Adaptive Thresholding | **PARTIAL** | Threshold adaptation parameters undefined; applied in which domain? | Specify statistic, window, adaptation constant |
| 5 | Fusion decision (implicit) | **FAIL — missing** | Diagram has no node where DWT+FrFT+TERMA outputs combine | Add explicit fusion/consensus node (voting, max-score, or decision-level) |
| 6 | P-QRS-T Wave Delineation | **PARTIAL** | No output artifact (onset/offset per beat) and no quality gate | Emit per-beat interval table; add rejection rule for failed delineation |
| 7 | R-peak detection benchmark | **FAIL — missing** | Novelty = peak detection, yet no sens/PPV/F1 vs `.atr`, no Pan-Tompkins/wqrs/gqrs baseline | Add block before features: detector sens/PPV/F1 vs reference, vs 3 baselines |
| 8 | Beat segmentation/windowing | **FAIL — missing** | 0.2 s pre / 0.4 s post window at 360 Hz not shown; features are per-beat | Add node between delineation and features |
| 9 | AAMI label mapping + record inventory | **FAIL — missing** | `N,S,V,F,Q` mapping decided in validation but absent from pipeline | Add label-harmonization node; also annotation cleaning (paced/fusion beats, quantization) |
| 10 | Temporal features (RR·HRV·PR·R1) | **PASS** | Matches validation feature set | — |
| 11 | Morphological features | **PASS** | Amplitude/width/slope/area | — |
| 12 | Statistical & Frequency | **PARTIAL** | FrFT-domain stats overlap with stage 3 — risk of duplicate/collinear features | Run the validation correlation filter after integration |
| 13 | Nonlinear (Entropy, Poincaré) | **PARTIAL** | Entropy needs a fixed length window (RR series), not a single beat | Define embedding dim/tolerance, window length |
| 14 | Integrated Feature Matrix | **PARTIAL** | No scaling/imputation, no near-zero-variance drop (checklist item 8) | Add fit-on-train-only scaler + variance filter |
| 15 | Train/Validation Split | **FAIL** | Wrong position; only 2-way; not record-wise; no test set; no CV | Move to stage 01b: record-wise DS1/DS2 (de Chazal) or StratifiedGroupKFold by record + untouched hold-out test |
| 16 | BorutaSHAP / SHAP importance | **PARTIAL** | Which base model? Must run per-fold on train only; selection must be inside CV | Wrap in a `Pipeline` so selection refits each fold; fix base estimator (LightGBM) |
| 17 | Selected Feature Subset | **PARTIAL** | No stability check (does SHAP pick the same features across folds?) | Add selection-frequency table across folds |
| 18 | Class imbalance handling | **FAIL — missing** | Validation flagged >1:10 imbalance; no SMOTE/class-weight/threshold-tuning node | Add inside CV only: class weights or SMOTE + decision-threshold tuning |
| 19 | XGBoost / RandomForest / LightGBM | **PARTIAL** | README promises **SVM** too — inconsistent; no hyperparameter search block | Add SVM; add nested/blocked CV hyperparameter search |
| 20 | ECG Arrhythmia Prediction | **PASS** | — | — |
| 21 | Metrics (Accuracy·Precision·Recall·F1·ROC-AUC) | **FAIL** | Accuracy first (proven meaningless at ~90% majority baseline); no balanced accuracy, macro-F1, specificity, PPV, PR-AUC | Primary = **balanced accuracy + macro-F1**; add specificity/PPV/PR-AUC per AAMI EC57; ROC-AUC per class (OvR) |
| 22 | Confusion Matrix | **PARTIAL** | Not normalized; no per-record breakdown | Add row-normalized + per-record slices |
| 23 | SHAP clinical interpretation | **PASS** | — but must use the final model on *held-out* test | Enforce test-only explanation |
| 24 | Ablation study | **FAIL — missing** | DWT-only / FrFT-only / TERMA-only / fusion; SHAP-selection on/off. Without this, "minor tweak" novelty dies | Add ablation block feeding the results table |
| 25 | Statistical significance | **FAIL — missing** | No repeated seeds, CI, or McNemar vs baselines | mean±std over ≥5 seeds + 95% CI + McNemar |
| 26 | Robustness / noise sweep | **FAIL — missing** | Industry expects SNR-degradation robustness for a denoising pipeline | Add AWGN 0–20 dB sensitivity curve |
| 27 | Error analysis | **FAIL — missing** | No misclassified-beat review, no clinical annotation of failure modes | Add post-eval error-analysis block |
| 28 | Reproducibility & registry | **FAIL — missing** | No seeds, config file, model persistence, run logging | Add `config.yaml` + fixed seeds + `models/` + run log |
| 29 | Model card / inference path | **FAIL — missing** | No post-evaluation deliverable for real use | Add model card + single-record inference demo |

**Score: 9 PASS / 9 PARTIAL / 11 FAIL** — all FAILs are *missing* blocks, not wrong ones. The
chain drawn is correct; it is incomplete.

## Is the novelty defensible?

As drawn: **no.** "DWT + FrFT + TERMA + SHAP + XGBoost" reads as a combination of known parts.
It survives review only if "minor tweak" is converted into measurable claims:

1. **Detector claim** — FrFT+TERMA fusion sens/PPV/F1 vs Pan-Tompkins/wqrs/gqrs on all 48 records.
2. **Ablation claim** — fusion beats each component individually (delta table).
3. **Parsimony claim** — SHAP-selected subset reaches non-inferior macro-F1 with N% fewer
   features (strongest, most defensible novelty).
4. **Stability claim** — selected features stable across folds (selection frequency ≥ k/K).

## Proposed pipeline (revised stages)

```
00 CONFIG & REPRO       seeds, config.yaml, data version hash, run log
01 DATA & LABELS        wfdb load → AAMI map → annotation/pace cleaning → DS1/DS2 record split  ← SPLIT FIRST
02 DENOISE + DETECT     DWT denoise → FrFT + TERMA fusion → R-peak detection
02b DETECTOR BENCHMARK  sens/PPV/F1 vs .atr, vs Pan-Tompkins/wqrs/gqrs          ← novelty gate
03 SEGMENT              0.2s/0.4s beat window, delineation QC, rejection
04 FEATURES             temporal / morphological / statistical-frequency / nonlinear → integrated matrix
05 TRAIN PREP           fit-on-train scaler, variance filter, correlation prune, class weights/SMOTE
06 CV TRAIN             StratifiedGroupKFold(by record) + hyperparameter search (LGBM/XGB/RF/SVM)
07 XAI SELECTION        BorutaSHAP inside each fold → subset + selection stability
08 EVAL (test, once)    balanced acc, macro-F1, spec/PPV, PR-AUC, OvR ROC-AUC, normalized CM
09 ABLATION             DWT|FrFT|TERMA|fusion × SHAP on/off
10 STATISTICS           5 seeds, 95% CI, McNemar vs baselines
11 ROBUSTNESS           AWGN SNR sweep, per-record generalization
12 ERROR ANALYSIS       misclassified beats, confusion slices, clinical failure modes
13 SHAP INTERPRETATION  test-set global summary + per-case waterfall
14 DELIVERABLES         model card, single-record inference demo, results tables → paper/
```

### Mermaid source

```mermaid
flowchart LR
    subgraph S00["00 CONFIG & REPRO"]
        CFG["config.yaml · seeds · data hash · run log"]
    end

    subgraph S01["01 DATA & LABELS  (SPLIT FIRST)"]
        RAW["Raw ECG · wfdb 48 recs"] --> AAMI["AAMI map N/S/V/F/Q<br/>annotation + pace cleaning"]
        AAMI --> SPLIT["Record-wise DS1/DS2 split<br/>(patient-disjoint)"]
    end

    subgraph S02["02 DENOISE + DETECT"]
        DWT["DWT denoising<br/>(db4, level, threshold)"]
        FRFT["FrFT fractional-domain<br/>projection"]
        TERMA["TERMA adaptive<br/>thresholding"]
        FUS["Fusion / consensus<br/>combining rule"]
        DWT --> FUS
        FRFT --> FUS
        TERMA --> FUS
        FUS --> RPEAK["R-peak / P-QRS-T<br/>delineation"]
    end

    subgraph S02B["02b DETECTOR BENCHMARK (novelty gate)"]
        BENCH["sens / PPV / F1 vs .atr<br/>vs Pan-Tompkins · wqrs · gqrs"]
    end

    subgraph S03["03 SEGMENT"]
        SEG["0.2 s pre / 0.4 s post beat window<br/>delineation QC · rejection"]
    end

    subgraph S04["04 FEATURES"]
        F1T["Temporal RR·HRV·PR"]
        F2T["Morphological amp·width·slope"]
        F3T["Statistical & frequency"]
        F4T["Nonlinear entropy·Poincaré"]
        INT["Integrated feature matrix"]
        F1T --> INT
        F2T --> INT
        F3T --> INT
        F4T --> INT
    end

    subgraph S05["05 TRAIN PREP (fit on train only)"]
        PREP["scaler · variance filter<br/>correlation prune · class weights/SMOTE"]
    end

    subgraph S06["06 CV TRAIN"]
        CV["StratifiedGroupKFold by record<br/>+ hyperparameter search<br/>LGBM · XGB · RF · SVM"]
    end

    subgraph S07["07 XAI SELECTION"]
        BSHAP["BorutaSHAP inside each fold"]
        SUBS["Selected subset +<br/>selection stability"]
        BSHAP --> SUBS
    end

    subgraph S08["08 EVAL (test, once)"]
        MET["balanced acc · macro-F1<br/>spec/PPV · PR-AUC · OvR ROC-AUC"]
        CM["row-normalized + per-record CM"]
    end

    subgraph S09["09 ABLATION"]
        ABL["DWT | FrFT | TERMA | fusion<br/>× SHAP on/off"]
    end

    subgraph S10["10 STATISTICS"]
        STAT["5 seeds · 95% CI · McNemar"]
    end

    subgraph S11["11 ROBUSTNESS"]
        ROB["AWGN 0–20 dB sweep<br/>per-record generalization"]
    end

    subgraph S12["12 ERROR ANALYSIS"]
        ERR["misclassified beats ·<br/>confusion slices · failure modes"]
    end

    subgraph S13["13 SHAP INTERPRETATION"]
        SHAPX["test-set global summary<br/>+ per-case waterfall"]
    end

    subgraph S14["14 DELIVERABLES"]
        OUT["model card · inference demo<br/>results tables → paper/"]
    end

    CFG --> RAW
    SPLIT --> DWT
    SPLIT --> RPEAK
    RPEAK --> BENCH
    BENCH --> SEG
    SEG --> F1T
    SEG --> F2T
    SEG --> F3T
    SEG --> F4T
    INT --> PREP
    PREP --> CV
    CV --> BSHAP
    SUBS --> MET
    MET --> CM
    CV --> ABL
    ABL --> STAT
    STAT --> ROB
    ROB --> ERR
    CM --> SHAPX
    ERR --> SHAPX
    SHAPX --> OUT
```

## Implementation plan

| Step | Action | Artifact |
|---|---|---|
| 1 | Write corrected pipeline diagram + stage contracts | `docs/pipeline.md` (mermaid source, pass/fail table) |
| 2 | Scaffold stage modules (config, seeds, record split) | `pipeline/` package, `config.yaml` |
| 3 | Implement 02–04: DWT/FrFT/TERMA fusion + detector benchmark vs wfdb ann + Pan-Tompkins | detector results table |
| 4 | Implement 05–07: prep, grouped CV, in-fold BorutaSHAP, selection stability | feature-selection report |
| 5 | Implement 08–12: metrics, ablation, McNemar, SNR sweep, error analysis | `reports/` tables/figures |
| 6 | Implement 13–14 + fill `paper/main.tex` sections 4–6 | paper results |

## Decisions locked in

- **Split:** DS1/DS2 record-wise (de Chazal) — see `docs/split-rationale.md` for the
  proof from local data (rare-class support, comparability with published baselines).
- **Scope:** full pipeline 00–14 in the first implementation pass.
- **Diagram + audit location:** this file (`docs/pipeline.md`).
