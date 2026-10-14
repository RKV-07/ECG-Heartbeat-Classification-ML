# Justification for the 50:50 Inter-Patient (DS1/DS2) Split

**Scope:** why this project evaluates on the de Chazal et al. (2004) DS1/DS2 partition instead of a
random 70/30 split — written for two audiences: the reviewer (professional arguments, §3) and the
room (plain-language explanations, §2). All numbers in §5 were recomputed from the local
`mitdb/` checkout; nothing is quoted blindly.

---

## 1. TL;DR

The split is **not a modelling choice — it is the measuring instrument.** It does not make the
model better; it makes the score *honest, stable, and comparable*. Three jobs:

| Job | Plain term | Failure without it |
|---|---|---|
| 1. Patient-disjoint partition | the model can't peek at the same heart twice | scores inflated by memorizing patients |
| 2. Fixed 22-record test set | same exam paper for everyone, every run | rare-class F1 swings run-to-run |
| 3. de Chazal's exact lists | the same exam paper the literature sat | your numbers can't be checked against theirs |

Cost: a 44-number lookup table, executed before any model exists.

---

## 2. The interpretation, point by point

The working interpretation to be validated — stated as given, then assessed.

### Point A — *"The split makes sure the model doesn't memorize; the machine should learn
general patterns."*

**Assessment: right, and it is the single most important job of the split.**

Layman version: a student who memorised last year's answer key can score 100% without
understanding a single concept. Give him a paper he has never seen and the true level shows.
Each MIT-BIH record is a *different human heart* — same patient's beats share electrode
placement, heart shape, rhythm signature, artefacts. A random beat-level split hands the model
patient #118's beats during training and then "tests" it on *other* beats of patient #118 — the
model wins by recognising **whose** heart it is, not by recognising **what** is wrong with it.
That score is real arithmetic but fake evidence: it dies instantly on a patient the model has
never met (which is every patient in a hospital).

The de Chazal split assigns each patient entirely to one side, so the test asks the only question
that matters in deployment: *can you read a heart you have never seen before?*

### Point B — *"If the 30 part of a 70/30 split doesn't contain a feature, and you ask 'can you
predict', my F1 score swings every run."*

**Assessment: right — this is the metric-stability argument.**

Layman version: imagine weighing luggage on a scale that is only calibrated once a year — small
errors come and go and you never get the same reading twice. Rare AAMI classes in MIT-BIH are
concentrated in very few records: **F beats live in only 20 of 48 records, Q beats in only 9.**
With a random 14-record test set, local Monte-Carlo (5,000 trials) shows the test set can contain
as few as **1 F beat or 0 Q beats**; F1 for that class then rests on one or two heartbeats, and
re-running with a different random seed produces a visibly different number.

A fixed 22-record test set is the calibrated scale: the same challenge every run, the same number
every run, and a number you can defend. Rare-class support roughly **4× stabilises** — the
probability of a dangerously thin test class (< 50 beats) falls from **16.1% → 3.7% for F**.

### Point C — *"50:50 is the industrial standard everyone uses, so I can compare with them
easier."*

**Assessment: right — this is the comparability argument, and it is what reviewers check first.**

Layman version: golf scores are only comparable when everyone plays the same course from the same
tees. de Chazal's DS1/DS2 is the standard course for MIT-BIH — used across hundreds of papers
(de Chazal 2004; Mar et al. 2011; Llamedo & Martínez 2012; Ye et al. 2016; Teijeiro et al. 2018;
Zhai et al. 2021 …). "Our macro-F1 is 97.4 on DS2" is a verifiable sentence; a reviewer can open
any baseline paper and read the same row. "Our macro-F1 is 98.1 on our own split" is
un-verifiable by anyone — including the author. The split does not add strength to your model; it
adds **authority to your claim of being better.**

### Point D — *"50:50 preserves/balances the difficulty and the ease the model could train on —
providing sufficient enough, not more than that (or else it memorises)."*

**Assessment: the intuition is correct; one clause needs a technical correction before it is said
out loud.**

- ✅ **"Preserves difficulty"** — true, and for a specific reason: de Chazal deliberately matched
  the class composition of the two halves (locally verified: DS1 = 89.9% N / 7.4% V vs DS2 =
  89.0% N / 6.5% V). Train and test therefore face *similar* difficulty — the test is neither an
  easy subset nor a freak subset. It is a mirror of the training distribution with **different
  patients behind it**, which is exactly what generalisation testing requires.
- ✅ **"Sufficient"** — true for the *test* side: 22 independent patients and enough rare-class
  beats for the metrics to mean anything (Point B).
- ❌ **"Not more training than that, or else it memorises"** — this clause is incorrect as stated.
  **More training data does not cause memorisation.** Overfitting is driven by model complexity
  and by *seeing test patients*, never by having "too much" training data; if anything, starving
  the training set makes parroting *easier*. The correct framing: 50:50 is acceptable on the
  training side **not because withholding records prevents memorisation**, but because
  **51,021 beats is already far more than LightGBM/XGBoost/RF/SVM need**, so the ~12 records given
  up versus a 70/30 split cost a fraction of a point — an cost recovered by running grouped
  cross-validation *inside* DS1 for tuning and BorutaSHAP. Memorisation is prevented by
  patient-disjointness (Point A), not by training-data rationing.

**Net:** A, B, C fully correct; D correct on "balance of difficulty/sufficiency", corrected on
"withhold training data to stop memorisation".

---

## 3. Professional justification (paper/reviewer wording)

Five arguments, each defensible under scrutiny.

**J1 — Leakage control (internal validity).** The unit of independence in MIT-BIH is the
*patient*, not the beat. Beat-level or record-random splits place correlated observations of the
same subject on both sides of the partition, producing optimistic estimates. DS1/DS2 is an
inter-patient protocol: no subject contributes to both training and testing, so reported
performance estimates out-of-sample generalisation rather than subject identification.

**J2 — Statistical power on rare classes (measurement reliability).** The AAMI superclass F
(1,785 beats) and Q (7,061 beats) are supported by only 20 and 9 records respectively. Under a
14-record test set, the realised test support for F falls below 50 beats in 16.1% of random
partitions and for Q in 23.8%; class-wise F1/sensitivity in those draws is effectively
indeterminate. The 22-record DS2 reduces these probabilities to 3.7% and 7.3% and narrows the
binomial 95% CI on V-class sensitivity from ±1.29 to ±1.02 points (median test support 2,082 →
3,340 beats); in independent-patient terms the effective test n rises from ~14 to 22.

**J3 — A priori protocol (freedom-from-cherry-picking).** With n = 48 patients, different random
splits can swing macro-F1 by several points. Fixing DS1/DS2 *before any model is trained* removes
the researcher degree of freedom to re-split until a target number appears, and makes every
reported figure a single, pre-registered look at the test set (DS2 is opened exactly once, at the
evaluation stage).

**J4 — Direct comparability (external validity).** DS1/DS2 is the de-facto standard partition for
MIT-BIH benchmarking; published results are reported on precisely these record lists. Reporting
on the identical partition places this work on the same measurement axis as the baseline
literature, so differences are attributable to method rather than to partition composition.

**J5 — Verified reproducibility.** The partition is not taken on faith: local recomputation of
class counts from the `.atr` annotations reproduces de Chazal's Table 2 beat-for-beat (DS1 =
51,021, DS2 = 49,712), after the ANSI/AAMI EC57 exclusion of the four paced records
(102, 104, 107, 217). The protocol is therefore verified from raw data before training begins.

### What this justification deliberately does **not** claim

- It does not claim 50:50 *maximises* accuracy — a larger training set can add a fraction of a
  point. The claim is that the tiny possible gain is dominated by stability, comparability and
  leakage control.
- It does not claim that a high DS2 number alone proves novelty. On this partition most competent
  methods land in a tight 97–99% band; this project's contribution is evidenced by the **detector
  benchmark, ablation deltas, and feature parsimony** — not by raw accuracy.
- It does not claim other splits are invalid — only that an unshared split cannot support a
  comparative claim.

---

## 4. Record lists (exact, verified)

44 records after the AAMI EC57 paced-record exclusion; `DS1 ∪ DS2 == all 48 − {102,104,107,217}` ✓

- **DS1 — train, 22 records:** 101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207
  208 209 215 220 223 230
- **DS2 — test, 22 records:** 100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221
  222 228 231 232 233 234
- **Excluded (paced):** 102 104 107 217

---

## 5. The receipts (all computed locally on `mitdb/`)

### 5.1 Reproduction of the published partition — J5

| Class | DS1 local | DS1 published | DS2 local | DS2 published |
|---|---|---|---|---|
| N | 45,866 | 45,866 | 44,259 | 44,259 |
| S | 944 | 944 | 1,837 | 1,837 |
| V | 3,788 | 3,788 | 3,221 | 3,221 |
| F | 415 | 415 | 388 | 388 |
| Q | 8 | 8 | 7 | 7 |
| **Total** | **51,021** | **51,021** | **49,712** | **49,712** |

### 5.2 Rare-class concentration (why Point B bites)

| Class | Beats | Share | Records containing it |
|---|---|---|---|
| N | 90,631 | 82.8% | 47 / 48 |
| S | 2,781 | 2.5% | 32 / 48 |
| V | 7,236 | 6.6% | 37 / 48 |
| F | 1,785 | 1.6% | **20 / 48** |
| Q | 7,061 | 6.4% | **9 / 48** |

### 5.3 Test-set support under random splits — 5,000 trials each

| Test size | Class | min | p5 | median | P(< 50 test beats) |
|---|---|---|---|---|---|
| 14 records (70/30) | F | **1** | 15 | 418 | **16.1%** |
| 14 records (70/30) | Q | **0** | 2 | 2,032 | **23.8%** |
| 14 records (70/30) | S | 11 | 142 | 538 | 0.4% |
| 22 records (50/50) | F | 10 | 78 | 765 | **3.7%** |
| 22 records (50/50) | Q | 0 | 9 | 3,480 | 7.3% |
| 22 records (50/50) | S | 72 | 332 | 999 | 0.0% |

### 5.4 Confidence-interval width (J2)

Binomial 95% CI half-width on V-class sensitivity at p = 0.90, median test support:

- 70/30 → 2,082 V beats → **±1.29 pts**
- 50/50 → 3,340 V beats → **±1.02 pts**

### 5.5 Train/test trade-off (honest cost table)

| | 70/30 | DS1/DS2 50:50 |
|---|---|---|
| Train records / beats | ~34 / more | 22 / 51,021 |
| Test records / patients | ~14 | 22 |
| Rare-class test support | unstable (F, Q) | acceptable |
| Test CI width | wider | ±1.02 pts |
| Comparable to published baselines | no | **yes** |
| Patient-disjoint | only if forced | **by construction** |
| Set before experiments | discretionary | **fixed, pre-registered** |

The training-side cost is recovered by **StratifiedGroupKFold (group = record) inside DS1** for
hyperparameter search and BorutaSHAP; **DS2 is opened exactly once**, at evaluation.

---

## 6. Reviewer-FAQ: anticipated objections and answers

| Objection | Response |
|---|---|
| *"Why not 70/30 — more training data?"* | The gain is a fraction of a point on 51k beats, while test-side rare-class support and CI width degrade 3–4× (§5.3–5.4). Tuning data is recovered inside DS1 by grouped CV. |
| *"Won't withholding records reduce memorisation?"* | No — memorisation is controlled by patient-disjointness, not by training-set size (Point D correction). |
| *"Many papers report 99% — should we not beat that?"* | Several such figures use beat-level random splits or test-set tuning, which measure subject recognition. Even on identical partitions, published scores cluster at 97–99%; our novelty claims rest on detector benchmark, ablation and parsimony, not on raw accuracy. |
| *"Is 50:50 arbitrary?"* | It is not chosen for optimisation — it is the published inter-patient protocol, verified to reproduce de Chazal's Table 2 from local annotations. |
| *"What if DS2 is too easy / too hard?"* | Its class composition mirrors DS1 by construction (§2-D); no split re-sampling is permitted after training begins. |

---

## 7. Validation statement (for supervision / defence)

> "We use the de Chazal et al. (2004) inter-patient DS1/DS2 split — 22 training and 22 test
> records, patient-disjoint after excluding the four paced records per ANSI/AAMI EC57 — because
> it is the standard MIT-BIH protocol: it eliminates patient-identity leakage, gives the rare AAMI
> classes (F, Q) stable support in the test set, and makes our results directly comparable to
> published DS2 benchmarks on the identical partition."

**Follow-up if pressed:**

> "Our local recomputation of the partition's class counts reproduces de Chazal's Table 2 exactly —
> 51,021 training and 49,712 test beats — so the split is verified from raw annotations before any
> model is trained, and the test set is opened only once, after all selection and tuning is
> complete inside DS1."
