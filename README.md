# Arrythmia-NP-XAI

The ECG Arrhythmia Classification using Novel Peak detection and Explainable AI



> More details would be added soon


---
basic idea

so our project is arrythmia classifiaction using novel peak detection of 1d time series ECG signal using MIT-BIH Dataset.

Novel peak detection includes (Fusion algorithm (FrFT + TERMA and DWT denoise)) and Feature optimization using XAI (SHAP)

And the classification traning is done by LIGHTGBM, XGBoost, RandomForest, SVM .


Related Research Paper's are
https://www.nature.com/articles/s41598-021-97118-5
---
First thing i want to do with this project is to Data validate and identify the core findings before the pre-processing

1. What kind of data exisits
2. is it balanced or  unbalanced (class imbalance ratio) and validation for smote/ downsampling if worse than 1:10
3. what kind of fit we have (over, under, perfect)
4. Dataset statistics
5. Data validation (nulls, Duplicate enteris)
6. calculate the bias and  varince and compare it with optimal one for this kinda datasets
7. best ratio for traning and testing data
8. Variance threshold (features with near-zero variance could be removed)
9. Outlier detection Z-score / IQR ( The count of data points lying beyond 3 standard deviations or 1.5 times the Interquartile Range. )
10. pearson/spearman Correlation Coefficent : (Measures linear or monotonic relationships between features. Multi-collinearity (features correlated with each other > 0.8) should be removed to stabilize linear models.)
11. Mutual Information Score: Measures how much information a feature shares with the target. Features with a score near 0 can safely be dropped.
12. Target Leakage Metrics: Unusually high correlation (e.g., > 0.95) between a non-target feature and the target variable. This often signals that the feature contains information from the future that won't be available during production inference.
