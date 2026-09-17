# ECG-Heartbeat Classification

### Overview
the manual classification of thousands of patients data is labour intensive and also quite hard. But many come up with different ML approachs to solve this problem yet it stil
can't accessable and requires contant training as in time pasess.

### How does this helps
We are trying to create a open and transparent way to use simple frameworks to help extensively to recreate this classification with there own host system.

### Context
ECG (Electro Cardiogram) captures the electrical activity of the heart overtime.

** Heart Arrhythmia** indicates abnormal heart rhythm and may lead to serious health problems

Manual ECG interpretation i slow, expert-dependent, and prone to variability.

we are classifiying indvidual heartbeat segments [R-peaks,RR intervals]

reliable arrhythmia detection supports early diagnosis and reduced manual workload

### Core problem statement can be reduced as
Devlop and compare automated ECG heartbeat, classification methods using pre-processed ECG heartbeats, head-carfted features, using reliable and latest public data set from physionet

these Ml approach are credit to appropriate researches, to uses there findings and limitations to excel to create a good classification model.

| Year | Author | Method | Major Finding/ Limitation |
|------|--------|--------|---------------------------|
| 2019 | Rajkumar et al. | Deep learning for ECG arrhythmia classification | learns ECG patterns automatically; May require a large annotated data |
| 2021 | Ahmed et al. | Multimodal ECG image fusion using GAF, MTF, RP | Imporves the time-series representation |

---
### Objectives
- [ ] Preprocess ECG signals and extract fixed-length heartbeat segments, Finding the good fit.
- [ ] Extract the Hand Crafted features such as HRV, RR Interval, mean, variance, Amplitude
- [ ] Make features into clean Tablular data with features.
- [ ] Train and compare Classifier's such as SVM, AdaBoost, **Random Forest**, lightGBM.
- [ ] Evaluating Models using precision, recall, accuracy, and macro F1 Score.

---
### Methodolgy
- [ ] Data Collection 
- [ ] Data preprocessing
- [ ] Feature Extraction
- [ ] Model / Algorithm
- [ ] Sytem implementation
- [ ] Decision

---
### DataSets
- ECG datasets Containing two-lead ECG signals, R-peak postions and beat annotations
- Example Open sources : MIT-BIH and PhysioNet
- lables include normal and arrhythmia beat categories
- Class imbalance is handled using SMOTE only on traning data.

### Novel
- Using XG boost algorithm
-  Fractional Fourier Transform (FrFT) and Two-Event Related Moving-Averages (TERMA).
essentially rotates the 1D ECG signal dynamically within the time-frequency plane. This rotation exposes hidden R-peaks and intervals that traditional wavelets miss,
The engineered mathematical vectors are then fed into lightweight ML classifiers (like optimized SVMs or Random Forests), yielding state-of-the-art results even when cross-tested across entirely different hospital databases
- Unlike using PCA or LDA, Using morphological features extraction using WHO(Wild Horse Optimization), GPC and PSO to extract the ECG feature matrices. or even BioSPPy or NeuroKit2 
- Evaluation using Macro G-Mean, Brier Score, AUPRC.
  
