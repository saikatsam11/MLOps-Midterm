# Subgroup calibration: reproduction guide

Group 5, *Uncertainty analysis for bias-aware toxicity classification*.
This is **Student 4's part: subgroup calibration**.

**Task:** calculate ECE and Brier score. Compare calibration across identity
groups. Apply temperature scaling or another suitable calibration method.

**Short answer:** the model's confidence is not trustworthy, and it is least
trustworthy for the same groups the error analysis flagged.

- **The model over-predicts toxicity everywhere.** Its average predicted
  probability is 0.131 against an actual toxic rate of 0.072.
- **Calibration is significantly worse for 10 of the 12 identity groups** than
  for the rest of the data. The two exceptions are Asian and Christian — the
  same two exceptions [Student 1](README_SUBGROUP_ANALYSIS.md) found for error
  rates, reached independently.
- **Platt scaling fixes it; temperature scaling does not.** ECE falls from
  0.0584 to 0.0060, a 90% reduction, with ROC-AUC unchanged to six decimal
  places.

> Content warning: the dataset contains abusive and offensive text.

---

## Contents

1. [Results](#1-results)
2. [A note on the toxicity label](#2-a-note-on-the-toxicity-label)
3. [Reproduce](#3-reproduce)
4. [Outputs](#4-outputs)
5. [Method](#5-method)
6. [Limitations](#6-limitations)

---

## 1. Results

**Setup:**

- **Model:** the project's TF-IDF + logistic regression model. Scores are read
  from `artifacts/per_comment_predictions_4538.parquet`, produced by Student 1,
  so all four parts use the same rows, labels and groups.
- **Toxic label:** `target >= 0.6`, matching Student 1. See
  [section 2](#2-a-note-on-the-toxicity-label) — this choice matters more than
  it looks.
- **Split:** the 100,000-comment identity hold-out is split 30/70 into a
  **calibration set** (29,987 rows) and a **test set** (70,013 rows), stratified
  on label and on the rarest group each comment mentions. Every recalibration
  method is *fitted* on the calibration set and *reported* on the test set.
- **Groups analysed:** the 12 groups with at least 500 comments, matching
  Student 1's cut-off.
- **Binning:** 10 equal-mass (quantile) bins.

### 1.1 The model is overconfident everywhere

Calibration asks a different question from accuracy: among the comments scored
*p*, are *p* of them actually toxic? Reliability on the test set, before any
correction:

| mean predicted | observed toxic | gap |
|---|---|---|
| 0.0021 | 0.0010 | +0.0011 |
| 0.0238 | 0.0113 | +0.0125 |
| 0.1203 | 0.0564 | +0.0639 |
| 0.2761 | 0.1305 | +0.1456 |
| 0.7547 | 0.4541 | +0.3006 |

(Five of the ten bins; the full table is in `metrics/calibration.json` under
`overall.raw.reliability_table`.)

Every gap is positive and they grow with confidence. Comments the model scores
around 0.75 are toxic only 45% of the time.

- **ECE 0.0584**, **MCE 0.3006**, **Brier 0.0569**.
- Murphy decomposition of the Brier score: reliability 0.0116, resolution
  0.0175, uncertainty 0.0671, with a −0.0043 within-bin residual.
- Because every bin's gap has the same sign, ECE here reduces exactly to
  |mean(p) − mean(y)|. It is therefore insensitive to the binning scheme:
  equal-mass and equal-width give 0.0586 on the full hold-out, as does every
  bin count from 5 to 20. The miscalibration is a pure systematic shift, not a
  shape problem — which is why a two-parameter correction works so well.

Plot: `plots/calibration/reliability_overall.png`.

### 1.2 Calibration is worse for ten of the twelve groups

Each group's ECE against its **background** (all other test comments), both
measured on the same bootstrap resample, with Holm correction over the 12
groups:

| Group | n | base rate | ECE: group | ECE: background | Gap [95% CI] |
|---|---|---|---|---|---|
| white | 4,300 | 0.166 | 0.1438 | 0.0528 | +0.0909 [+0.081, +0.103] * |
| black | 2,561 | 0.189 | 0.1435 | 0.0553 | +0.0882 [+0.076, +0.104] * |
| muslim | 3,647 | 0.133 | 0.1379 | 0.0540 | +0.0839 [+0.074, +0.096] * |
| latino | 364 | 0.102 | 0.1266 | 0.0581 | +0.0685 [+0.044, +0.104] * |
| gay / lesbian | 1,936 | 0.182 | 0.1142 | 0.0572 | +0.0570 [+0.045, +0.076] * |
| psychiatric or mental illness | 845 | 0.137 | 0.0993 | 0.0579 | +0.0414 [+0.023, +0.064] * |
| transgender | 443 | 0.104 | 0.0934 | 0.0582 | +0.0352 [+0.013, +0.065] * |
| male | 7,718 | 0.098 | 0.0847 | 0.0551 | +0.0296 [+0.024, +0.036] * |
| female | 9,334 | 0.083 | 0.0836 | 0.0545 | +0.0291 [+0.024, +0.035] * |
| jewish | 1,331 | 0.082 | 0.0848 | 0.0579 | +0.0269 [+0.015, +0.044] * |
| asian | 802 | 0.075 | 0.0633 | 0.0584 | +0.0049 [−0.010, +0.022] |
| christian | 6,935 | 0.051 | 0.0612 | 0.0580 | +0.0032 [−0.002, +0.009] |

`*` marks a gap that stays significant after Holm correction (all at p < 0.01;
the exact value is floored by the number of bootstrap resamples).

**The same ten groups, and the same two exceptions, as Student 1's error-rate
analysis.** Two independent measurements — his on *whether* the model is wrong,
this one on *how certain it is while being wrong* — agree on which groups are
affected.

Brier skill scores are negative for 8 of the 12 groups, meaning that in squared
error the model does worse than simply predicting that group's own base rate.

Plot: `plots/calibration/reliability_groups.png`.

### 1.3 Platt scaling fixes it; temperature scaling does not

All three methods are fitted on the calibration set by minimising negative
log-likelihood, and reported on the test set:

| Method | fitted | ECE | MCE | Brier | ROC-AUC |
|---|---|---|---|---|---|
| raw | — | 0.0584 | 0.3002 | 0.0569 | 0.909173 |
| temperature | T = 0.980 | 0.0568 | 0.3023 | 0.0568 | 0.909173 |
| **Platt** | **a = 0.710, b = −1.439** | **0.0060** | **0.0249** | **0.0444** | **0.909173** |
| group-aware Platt | a, b + 12 group terms | 0.0061 | 0.0257 | 0.0443 | 0.909725 |

- **Temperature scaling is almost a no-op here.** For a logistic regression,
  dividing the logit by *T* only rescales the fitted weights, and the model is
  already trained with log loss. T = 0.980 is close to 1 and ECE barely moves.
- **Platt scaling cuts ECE by 90%.** The large negative intercept, b = −1.439,
  is the correction the model needs; see [section 2](#2-a-note-on-the-toxicity-label).
- **ROC-AUC is identical to six decimal places** for temperature and Platt,
  because both are monotone in the logit. Calibration is corrected at provably
  zero cost to every ranking metric in the mid-term report, including the
  subgroup, BPSN and BNSP AUCs.

### 1.4 What survives the correction

Raw ECE tracks a group's base rate: a model that over-predicts globally has
more absolute room to be wrong where it predicts more. Platt removes that
global shift, so the ECE that remains is group-specific miscalibration that
base rate alone cannot explain — and the ranking changes:

| Group | ECE raw | ECE after Platt |
|---|---|---|
| gay / lesbian | 0.1142 | **0.0513** |
| latino | 0.1266 | 0.0387 |
| black | 0.1435 | 0.0302 |
| white | 0.1438 | 0.0259 |
| transgender | 0.0934 | 0.0251 |
| jewish | 0.0848 | 0.0193 |
| psychiatric or mental illness | 0.0993 | 0.0190 |
| muslim | 0.1379 | 0.0176 |
| asian | 0.0633 | 0.0139 |
| male | 0.0847 | 0.0100 |
| christian | 0.0612 | 0.0073 |
| female | 0.0836 | 0.0069 |

A 7× spread remains between the best- and worst-calibrated groups. Gay/lesbian
becomes the worst — and is the only group Student 1 found significantly worse
on **both** false positives and false negatives.

### 1.5 Group-aware scaling adds nothing

Fitting a separate offset per identity group, on top of Platt, changes ECE for
no group significantly: every 95% interval straddles zero and every
Holm-adjusted p-value is close to 1. Overall ECE is 0.0061 against 0.0060 for
plain Platt.

Two parameters are enough. This is worth stating because the alternative —
fitting a different probability mapping for each demographic group — is both
unnecessary here and harder to defend, since a comment can mention several
identities at once.

---

## 2. A note on the toxicity label

The model was **trained** with the label `target >= 0.5`. Student 1's shared
file, and therefore this analysis, labels toxic as `target >= 0.6`. The model
is predicting one event and being scored against a rarer one, so part of the
over-prediction reported in section 1.1 is this definitional gap rather than a
defect in the model. A negative Platt intercept is exactly what absorbing such
a shift looks like, and the fitted value is b = −1.439.

The comparisons in section 1.2 are unaffected, because every group is measured
under the same fixed label. The absolute ECE figures are not, and should always
be quoted together with the label that produced them.

The label is derived from the raw `target` column rather than read from the
shared file, so the whole analysis can be re-run at the training threshold with
`--label-threshold 0.5` if the group decides to standardise on it.

---

## 3. Reproduce

### 3.1 Prerequisites

Do Steps 1–3 of [README_TRAINING.md](README_TRAINING.md), then produce the
shared predictions file as described in
[README_SUBGROUP_ANALYSIS.md](README_SUBGROUP_ANALYSIS.md) section 4. After
that you need only:

- `artifacts/per_comment_predictions_4538.parquet`

Packages: `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyarrow`, `matplotlib`.
Check with:

```bash
python -c "import numpy, pandas, scipy, sklearn, pyarrow, matplotlib; print('ok')"
```

No model files, no GPU and no training are needed — this stage reads scores
only.

### 3.2 Run

```bash
dvc repro calibration
```

| Stage | Script | Time |
|---|---|---|
| `calibration` | `src/calibration.py` | about 2 min at `--boot 2000`; most of it is the bootstrap |

To run the script directly instead:

```bash
python src/calibration.py --preds artifacts/per_comment_predictions_4538.parquet --boot 2000
```

Useful flags: `--label-threshold` (default 0.6), `--boot` (default 500, use 100
while iterating), `--outdir` (default `.`).

### 3.3 What you should see

The run prints four tables. The first line of the third is:

```
white                               0.1438  0.0528  +0.0909   [+0.081,+0.103]  0.0060 *
```

Seeds are fixed (`SEED = 42`), so the point estimates match the committed
`metrics/calibration.json` exactly. Bootstrap interval endpoints move in the
third decimal if `--boot` is changed; the significance decisions do not.

---

## 4. Outputs

| File | In git | Content |
|---|---|---|
| `metrics/calibration.json` | yes | Every number in section 1: the fitted parameters, overall and per-group ECE, MCE, Brier with its Murphy components, bootstrap CIs, reliability tables, and the Holm-corrected group and method comparisons |
| `plots/calibration/reliability_overall.png` | yes | Reliability diagram, raw against recalibrated |
| `plots/calibration/reliability_groups.png` | yes | The same, one panel per identity group |
| `plots/calibration/monotone_collapse.png` | yes | Max softmax probability against \|logit margin\| (see below) |
| `artifacts/calibration_folds.parquet` | no (DVC) | `id` → `calib` / `test`, so Students 2 and 3 can reuse the same split |

### A note for Students 2 and 3

`monotone_collapse.png` shows that for this binary logistic regression,
**maximum softmax probability, predictive entropy and logit margin are monotone
transformations of one another**. Spearman correlation between any pair is
1.000000. They produce identical rankings and therefore identical AUROC for
error detection. Genuine diversity needs an ensemble — bagging over bootstrap
resamples, or MC dropout on the DistilBERT model. Re-running the logistic
regression with a different seed will not help: the objective is convex, so the
fitted model is identical.

---

## 5. Method

| Step | How |
|---|---|
| **Split** | 30/70 calibration/test, stratified on (label, rarest group mentioned). Rarest-wins assignment keeps small groups proportionally represented on both sides, which a plain random split does not guarantee. Required because a recalibration map fitted and evaluated on the same rows reports its own training fit. |
| **ECE** | Weighted mean of \|mean predicted − observed\| over 10 equal-mass bins. Equal-mass rather than equal-width because the toxic rate is low and equal-width bins would put almost all mass in one bucket. |
| **MCE** | The largest single-bin gap, reported alongside ECE because ECE averages away a locally broken region. |
| **Brier** | Mean squared error on probabilities, with the Murphy decomposition into reliability, resolution and uncertainty. The decomposition is computed on binned forecasts, so the three parts leave a small within-bin residual, reported as `residual`. |
| **Brier skill score** | 1 − Brier / (base rate × (1 − base rate)). Raw Brier is not comparable across groups, because the uncertainty term depends on each group's base rate; the skill score and the reliability component are. |
| **Temperature scaling** | σ(z / T), one parameter, fitted by minimising NLL on the calibration set (bounded scalar minimisation). |
| **Platt scaling** | σ(az + b), two parameters, L-BFGS-B on the calibration-set NLL. Preferred to temperature for this model because the intercept absorbs a shift in the positive rate, which pure temperature cannot. |
| **Group-aware Platt** | σ(az + b + g·w), with one indicator per identity group. A single model rather than one per group, which handles comments that mention several identities. |
| **Confidence intervals** | Percentile bootstrap, seed 42. A group and its background are drawn from the same resample, so the comparison is paired. |
| **Significance** | Two-sided bootstrap p-value on the group-minus-background ECE difference, with Holm correction over the 12 groups, alpha 0.05. The smallest reportable p-value is bounded by the number of resamples: at `--boot 2000` that floor is about 0.006, so differences are reported as p < 0.01 rather than at an exact value. |

---

## 6. Limitations

- **Label mismatch:** the model was trained at `target >= 0.5` and is evaluated
  here at `target >= 0.6`. See [section 2](#2-a-note-on-the-toxicity-label).
- **Raw ECE tracks base rate.** Absolute calibration error is larger where the
  model predicts larger probabilities, so the section 1.2 ranking is partly a
  base-rate effect. Section 1.4 reports the base-rate-independent residual; the
  post-Platt figures there are descriptive and carry no significance test.
- **Only one model is analysed:** TF-IDF + logistic regression. A contextual
  model would very likely be miscalibrated in the opposite direction —
  over-confident through over-fitting rather than through a shifted positive
  rate.
- **Small groups:** latino (364 test comments) and transgender (443) have wide
  intervals. Their gaps are significant but imprecise.
- **Overlapping membership:** a comment can mention several identities and is
  counted in each group, so the group rows are not independent of one another.
- **Identity labels are incomplete:** group membership comes from crowd-worker
  annotations, which exist only for part of the dataset.
- **ECE is a biased estimator** and depends on the binning scheme in general.
  It happens not to here (section 1.1), but that is a property of this model's
  error pattern, not a general guarantee.

---

## References

- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). *On Calibration of
  Modern Neural Networks.* ICML.
- Platt, J. (1999). *Probabilistic Outputs for Support Vector Machines and
  Comparisons to Regularized Likelihood Methods.* Advances in Large Margin
  Classifiers.
- Murphy, A. H. (1973). *A New Vector Partition of the Probability Score.*
  Journal of Applied Meteorology 12(4).
- Naeini, M. P., Cooper, G. F., Hauskrecht, M. (2015). *Obtaining Well
  Calibrated Probabilities Using Bayesian Binning.* AAAI.
- Borkan, D., Dixon, L., Sorensen, J., Thain, N., Vasserman, L. (2019).
  *Nuanced Metrics for Measuring Unintended Bias with Real Data for Text
  Classification.* WWW '19 Companion. arXiv:1903.04561.
- Li, Q. et al. (2024). *Reference-free Hallucination Detection for Large
  Vision-Language Models.* Findings of EMNLP 2024 (base paper for the group
  project).
