# Data validation report — MIT-BIH (pre-preprocessing)

beats: 109460 | features: 20 | runtime: 226s

## Summary

| check | status | finding |
|---|---|---|
| 1,4 inventory & statistics | PASS | 48 records, 24.07 h |
| 5 nulls & duplicates | PASS | nans=0, dup_dats=0 |
| 2 class imbalance | WARN | worst ratio 50.78:1 |
| 3 fit type | PASS | good-fit (histgb) |
| 6 bias/variance | WARN | high-variance, gap=0.058 |
| 7 train/test ratio | PASS | best random 80/20, inflation=0.5631 |
| 8 variance threshold | WARN | drop 1 |
| 9 outliers | WARN | 6 flagged |
| 10 correlation | WARN | drop 6 |
| 11 mutual information | PASS | near-zero: [] |
| 12 target leakage | PASS | auc flags=0, structural=['rr_next'] |

## 1+4. Inventory & dataset statistics

- records: 48 (all parsed from RECORDS)
- fs: [360] Hz | samples/record: [650000]
- leads/record: ['MLII,V1', 'MLII,V2', 'MLII,V4', 'MLII,V5', 'V5,MLII', 'V5,V2']
- total duration: 24.07 h | total beats: 109460
- beats/record: min=1517, median=2218, max=3362

## 5. Nulls & duplicates

- NaN samples in physical signal: 0 (WFDB fixed-point: nulls impossible by construction)
- max flatline run: 265 samples (0.7 s)
- duplicate .dat records: none
- duplicate annotation sequences: none

## 2. Class imbalance

- counts: {'N': 90600, 'S': 2781, 'V': 7235, 'F': 1784, 'Q': 7060}
- ratios vs N: {'S': 32.58, 'V': 12.52, 'F': 50.78, 'Q': 12.83} | worst: 50.78:1
- recommendation: worst pair 50.78:1 > 10.0:1 — use class weights as baseline; SMOTE only on the feature table inside CV folds (never before split); downsampling N to ~3:1 is the cheaper alternative

## 3. Fit type

- verdict: **good-fit** (best: histgb)
- logreg: train=0.8673, val=0.8656, gap=0.0017
- histgb: train=0.9914, val=0.9573, gap=0.0341
- reference: 5-class MIT-BIH beat tasks typically reach 0.75-0.95 balanced accuracy

## 6. Bias / variance

- verdict: **high-variance** (train=0.9925, cv=0.9344, gap=0.058)
- optimal band: gap <= 0.05 with cv balanced accuracy 0.75-0.95 for this data regime

## 7. Train/test ratio

- logreg|80/20: 0.8642 ± 0.0032
- logreg|70/30: 0.8642 ± 0.0017
- logreg|60/40: 0.8655 ± 0.0017
- histgb|80/20: 0.9531 ± 0.0056
- histgb|70/30: 0.9513 ± 0.0017
- histgb|60/40: 0.9527 ± 0.0041
- record-wise 70/30 (histgb): 0.39
- random-split inflation: 0.5631
- recommendation: report record-wise as primary metric; keep a random stratified ratio only for ablation

## 8. Variance threshold

- near-zero variance features: ['zcr']

## 9. Outliers (z>3 / IQR 1.5x)

- flagged (> 5.0% outliers): ['energy', 'mean_amp', 'r_amp', 'rel_r_amp', 'rr_ratio', 't_amp']
- rr_prev: z3=0.174%, iqr=2.714%
- rr_next: z3=0.174%, iqr=2.713%
- rr_ratio: z3=1.501%, iqr=21.891%
- qrs_width: z3=0.484%, iqr=0.0%
- r_amp: z3=2.198%, iqr=6.251%
- p2p: z3=0.682%, iqr=1.456%
- max_upslope: z3=1.365%, iqr=1.754%
- max_downslope: z3=0.0%, iqr=0.0%
- energy: z3=1.084%, iqr=5.671%
- zcr: z3=1.596%, iqr=4.013%
- mean_amp: z3=0.629%, iqr=5.178%
- std_amp: z3=2.426%, iqr=3.753%
- skewness: z3=0.033%, iqr=0.341%
- kurtosis: z3=0.045%, iqr=0.111%
- qrs_area: z3=2.311%, iqr=4.172%
- t_amp: z3=1.336%, iqr=10.667%
- pre_mean: z3=0.695%, iqr=4.857%
- rel_r_amp: z3=1.637%, iqr=6.679%
- crest: z3=0.005%, iqr=0.014%
- diff_energy: z3=1.401%, iqr=2.859%

## 10. Correlation (Pearson / Spearman)

- max |pearson| off-diagonal: 0.942 | spearman: 0.938
- pairs > 0.8: [('r_amp', 'rel_r_amp', np.float64(0.937)), ('p2p', 'std_amp', np.float64(0.886)), ('p2p', 'diff_energy', np.float64(0.803)), ('max_downslope', 'diff_energy', np.float64(0.821)), ('mean_amp', 'pre_mean', np.float64(0.899)), ('std_amp', 'qrs_area', np.float64(0.942)), ('skewness', 'kurtosis', np.float64(0.86))]
- dropped (lower MI member): ['diff_energy', 'max_downslope', 'mean_amp', 'r_amp', 'skewness', 'std_amp']

## 11. Mutual information

- rr_ratio: 0.2496
- rr_prev: 0.2176
- qrs_area: 0.2079
- std_amp: 0.1924
- kurtosis: 0.1778
- max_upslope: 0.1690
- skewness: 0.1690
- qrs_width: 0.1583
- rr_next: 0.1331
- zcr: 0.1259
- rel_r_amp: 0.1231
- p2p: 0.1055
- r_amp: 0.0994
- t_amp: 0.0959
- crest: 0.0945
- energy: 0.0769
- diff_energy: 0.0562
- max_downslope: 0.0556
- pre_mean: 0.0450
- mean_amp: 0.0278

## 12. Target leakage

- univariate AUC > 0.95: none
- structural (future-information): ['rr_next']
- note: structural flags are future-information features, not target copies

## Figures

![class distribution](figures/class_distribution.png)
![correlation](figures/correlation_heatmap.png)
![mutual information](figures/mi_scores.png)
![learning curves](figures/learning_curves.png)
![splits](figures/split_comparison.png)
