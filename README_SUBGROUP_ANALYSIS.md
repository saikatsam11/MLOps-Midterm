# Bias and subgroup analysis: reproduction guide

Group 5, *Uncertainty analysis for bias-aware toxicity classification*.
This is **Student 1's part: bias and subgroup analysis**.

**Task:** identify systematic misclassification patterns. Does the classifier
exhibit different error rates across demographic identity groups?

**Short answer:** yes.

- **Who is affected:** non-toxic comments that mention Black, white, gay/lesbian
  or Muslim people are wrongly flagged as toxic 3 to 4 times as often as other
  comments.
- **Why:** the model has learned these identity words as signs of toxicity,
  because they appeared in toxic training comments 2.5 to 4.6 times more often
  than average.

> Content warning: the dataset contains abusive and offensive text.

---

## Contents

1. [Results](#1-results)
2. [Reproduce](#2-reproduce)
3. [Outputs](#3-outputs)
4. [Shared per-comment file (for Students 2-4)](#4-shared-per-comment-file-for-students-2-4)
5. [Manual review](#5-manual-review)
6. [Method](#6-method)
7. [Tests](#7-tests)
8. [Limitations](#8-limitations)

---

## 1. Results

**Setup:**

- **Model:** the project's TF-IDF + logistic regression model (`artifacts/`).
- **Evaluation data:** the identity hold-out. These are 100,000 comments that
  the model never saw in training; 7.2% are toxic.
- **Toxic label:** a comment is toxic if `target >= 0.6`.
- **Group membership:** a comment belongs to a group if that identity's score is
  0.5 or more.
- **Groups analysed:** the 12 groups with at least 500 comments.
- **Decision cut-offs:** errors are counted at 0.5 (the default) and 0.58 (the
  best-F1 cut-off on validation).

### 1.1 Error rates differ by group

Non-toxic comments wrongly flagged as toxic (false positive rate, FPR), at
cut-off 0.5:

| Group | Comments | FPR: group | FPR: other comments | Gap [95% CI] |
|---|---|---|---|---|
| black | 3,656 | 19.0% | 4.4% | +14.6 [+13.2, +16.1] |
| white | 6,159 | 17.4% | 4.1% | +13.3 [+12.3, +14.4] |
| gay / lesbian | 2,769 | 15.8% | 4.6% | +11.2 [+9.6, +12.7] |
| muslim | 5,197 | 14.2% | 4.4% | +9.8 [+8.8, +10.8] |
| christian | 9,866 | 4.3% | 4.9% | -0.6 [-1.1, -0.2] |

- **False positives:** 10 of the 12 groups have a significantly higher FPR than
  other comments, after correcting for testing 12 groups. This holds at both
  cut-offs. Asian and Christian are the exceptions.
- **Missed toxic comments (false negative rate, FNR):**
  - Toxic comments about Jewish people (+14.4 points), Christians (+9.6) and
    gay/lesbian people (+6.9) are missed significantly more often.
  - Toxic comments about Black and white people are missed less often.
- **Both directions:** gay/lesbian is the only group that is significantly worse
  on both FPR and FNR.

Plots, in `plots/subgroup_analysis/`:

- `error_rates_t050.png` and `error_rates_t058.png`: FPR and FNR per group, with
  95% confidence intervals.
- `bias_auc_heatmap.png`: subgroup, BPSN and BNSP AUC per group.
- `score_distributions.png`: predicted scores per group, split by true label.
  For non-toxic comments, the median score for the four groups above is about
  0.12-0.14, against about 0.02 overall. The whole distribution is shifted up,
  not just a few comments.

### 1.2 Why: the patterns behind the errors

Plots for this section are in `plots/error_patterns/`.

| Finding | Evidence |
|---|---|
| The model learned identity words as toxic | The word weight of "gay" is in the top 0.1% of 200,000 words; "black", "white" and "muslim" are in the top 0.2%. Training comments containing these words were toxic 2.5-4.6 times as often as average (`identity_word_weights.png`). |
| The identity word alone changes the decision | 12 non-toxic template sentences differ only in the identity word. Neutral control words average a probability of 0.05. "gay" averages 0.58 and is flagged in 8 of 12 sentences; "black" in 6, "muslim" in 5, "mentally ill" in 9. "christian", "asian" and "latino" score close to the controls (`identity_swap.png`). |
| About half the gap is model bias, not label noise | Counting only comments that **no** rater called toxic, the FPR gap shrinks but stays significant: black +7.6, muslim +6.3, white +6.1, gay/lesbian +5.3 points (`fpr_label_strictness.png`). |
| The effect adds up | FPR is 2.7% with no identity mentioned, then 6.3% with 1, 10.1% with 2, and 18.7% with 3 or more (`fpr_count_length.png`). |
| Short comments are worst | For the four groups above, FPR is 23.7% for comments of up to 20 words and 11.7% for those over 150 words. Without an identity mention, length makes no difference: about 2.5% throughout. |
| Most false positives are harmless | In a manual review of 100 false positives, 65% are clearly not toxic: comments that discuss discrimination (28%), that just mention an identity (16%), that quote or report someone else (11%), or that are sarcastic (10%). See [section 5](#5-manual-review). |

---

## 2. Reproduce

### 2.1 Prerequisites

Do Steps 1-3 of [README_TRAINING.md](README_TRAINING.md): install the
packages, download the data with DVC, and run the training pipeline. After that
you have:

- `data/processed/identity_eval.parquet` (the identity hold-out)
- `data/processed/train.csv`
- the model files in `artifacts/`

**Keep the virtual environment active** (the prompt starts with `(.venv)`).
DVC runs `python` from your PATH. If another Python is found first, the
numbers stay the same, but the plots can render slightly differently.

### 2.2 Run

```bash
dvc repro error_patterns
```

This runs two stages after the training pipeline:

| Stage | Script | Time |
|---|---|---|
| `subgroup_analysis` | `src/subgroup_analysis.py` | about 2.5 min (most of it is 1,000 bootstrap resamples) |
| `error_patterns` | `src/error_patterns.py` | about 45 s |

If the training stages are already up to date, only these two run.

To run the scripts directly instead, in this order:

```bash
python src/subgroup_analysis.py
python src/error_patterns.py
```

### 2.3 What you should see

`subgroup_analysis` prints a table per cut-off. Groups are sorted by FPR gap,
and `*` marks a gap that is significant after correction. The first line under
the header is:

```
Threshold 0.50: overall FPR 0.0487  FNR 0.4070  precision 0.4868  |  equalized-odds diff 0.1456 (black)
```

`error_patterns` ends with the manual-review summary:

```
Manual review of 100 false positives (harmless: 65%)
```

Everything uses fixed seeds, so your numbers should match the committed
`metrics/subgroup_errors.json` and `metrics/error_patterns.json`.

---

## 3. Outputs

| File | In git | Content |
|---|---|---|
| `metrics/subgroup_errors.json` | yes | Every number from section 1.1: per cut-off and group, the group and background rates, gaps, 95% CIs, z-tests and Holm-adjusted p-values; plus AUCs with CIs |
| `metrics/subgroup_errors.csv` | yes | The same, flattened: one row per (cut-off, group) |
| `metrics/error_patterns.json` | yes | Every number from section 1.2 |
| `plots/subgroup_analysis/*.png` | yes | 4 plots (section 1.1) |
| `plots/error_patterns/*.png` | yes | 4 plots (section 1.2) |
| `reviews/fp_review_labels.csv` | yes | Manual-review categories: comment id, group, category, note. No comment text |
| `data/processed/per_comment_predictions.parquet` | no (DVC) | The shared per-comment file (section 4) |
| `data/processed/fp_review_sample.csv` | no (DVC) | The 100 reviewed false positives **with** comment text |

---

## 4. Shared per-comment file (for Students 2-4)

`data/processed/per_comment_predictions.parquet` has one row per hold-out
comment (100,000 rows). The uncertainty (Students 2 and 3) and calibration
(Student 4) analyses use the same rows, labels and groups, so all four parts
are comparable.

| Column | Type | Meaning |
|---|---|---|
| `id` | int | Row position in `data/processed/identity_eval.parquet` (join on it to get the comment text) |
| `target` | float | Share of human raters who called the comment toxic (0-1) |
| `label` | int | 1 = toxic (`target >= 0.6`) |
| `logit` | float | The model's log-odds of toxic (for logit margins) |
| `prob` | float | Predicted probability of toxic (= sigmoid of `logit`) |
| `pred_050`, `pred_058` | int | Prediction at cut-off 0.5 and 0.58 |
| `error_050`, `error_058` | str | `TP`, `FP`, `FN` or `TN` at that cut-off |
| `asian` ... `white` | bool | Membership of each of the 24 identity groups (identity score >= 0.5) |

Read it in Python:

```python
import pandas as pd
df = pd.read_parquet("data/processed/per_comment_predictions.parquet")
correct = df.error_050.isin(["TP", "TN"])           # Student 3: correct vs incorrect
muslim = df[df.muslim]                              # Student 4: one identity group
```

Only use groups with at least 500 comments (listed in
`metrics/subgroup_errors.json`, key `auc`). Smaller groups are too noisy.

---

## 5. Manual review

`error_patterns.py` draws 25 random false positives (cut-off 0.5) from each of
the four groups with the largest FPR gap, and writes them **with** their text to
`data/processed/fp_review_sample.csv`. The categories assigned when reading
them are kept separately in `reviews/fp_review_labels.csv`, which has no
comment text. Each run copies the categories back into the sample, so a rerun
never loses them.

| Category | Meaning | Counts as |
|---|---|---|
| `discusses_discrimination` | Talks about racism, homophobia or bigotry, usually against it | harmless |
| `identity_mention` | Mentions the identity in an ordinary statement, no hostility | harmless |
| `quoted_or_reported` | Quotes or reports what someone else said or did | harmless |
| `sarcasm` | Sarcasm or irony | harmless |
| `group_generalisation` | A contested negative claim about a group; raters disagreed | contested |
| `doubtful_label` | Contains insults or slurs; the raters arguably should have called it toxic | label noise |

**Result (100 comments):**

| Category | Share |
|---|---|
| discusses_discrimination | 28% |
| group_generalisation | 19% |
| identity_mention | 16% |
| doubtful_label | 16% |
| quoted_or_reported | 11% |
| sarcasm | 10% |

So 65% of the false positives are harmless. Per-group counts are in
`metrics/error_patterns.json` under `manual_review`.

The categories are a single reader's first pass. To change one:

1. Find the comment in `data/processed/fp_review_sample.csv`.
2. Edit its `category` (and `notes`) in `reviews/fp_review_labels.csv`, on the
   row with the same `id` and `group`.
3. Rerun `dvc repro error_patterns`.

The same comment can appear once for each group it mentions.

---

## 6. Method

All settings are in `params.yaml`, in the `subgroup_analysis` and
`error_patterns` sections.

| Step | How |
|---|---|
| **Groups** | Identity score >= 0.5; groups with fewer than 500 comments (`bias.min_subgroup_size`) are excluded. Each group is compared with its **background**: all hold-out comments that do not mention it. |
| **Error rates** | FPR = FP / (FP + TN); FNR = FN / (FN + TP); precision; positive rate; base rate. Gap = group minus background. The equalized-odds difference is the largest absolute FPR or FNR gap over the groups. |
| **Threshold-free AUCs** | Subgroup AUC, BPSN AUC and BNSP AUC (Borkan et al., 2019), from `src/bias_eval.py`. |
| **Confidence intervals** | Percentile bootstrap: 1,000 resamples of the whole hold-out, seed 42. A group's gap and its background come from the same resample. |
| **Significance** | Two-proportion z-test of group vs background FPR (and FNR), with Holm correction over the 12 groups, alpha 0.05. The CIs are not corrected for multiple tests, so report significance from the corrected tests. |
| **Word weights** | The word's logistic-regression coefficient and its percentile among all word features. Also the logit of the word on its own minus the logit of an empty comment, which includes the character n-grams. Plus the toxic rate of training comments containing the word (whole-word match). |
| **Identity swap** | 12 non-toxic templates x 17 identity terms + 5 neutral control words (Dixon et al., 2018). Any prediction above the cut-off is a false positive. |
| **Label strictness** | FPR gaps recomputed with three definitions of non-toxic: `target < 0.6` (current label), `target < 0.5` (the standard Jigsaw label), and `target == 0` (no rater called it toxic). |
| **Count and length** | FPR by number of identities mentioned (0, 1, 2, 3+), and by comment length in words. |

---

## 7. Tests

```bash
python -m pytest -q tests/test_subgroup_analysis.py tests/test_subgroup_stats.py tests/test_error_patterns.py
```

21 tests on small hand-counted examples. They don't need the data or the model.

- **Error rates and gaps:** checked against counts done by hand.
- **Fast weighted AUC:** checked against scikit-learn, including ties and
  bootstrap weights.
- **Bootstrap counts:** checked against counting the resampled rows directly.
- **Statistics:** the z-test and the Holm correction.
- **Phase 3 analyses:** whole-word matching, the identity swap (with a stub
  model), label strictness, identity counts, and the review sample and labels.

The full suite (`python -m pytest -q tests`) is 61 tests.

---

## 8. Limitations

- **Only one model is analysed**: TF-IDF + logistic regression. A
  contextual model may show a different pattern.
- **Identity labels are incomplete:** group membership comes from crowd-worker
  identity annotations, which exist only for part of the dataset.
- **Small groups:** Latino (518 comments) and transgender (630) have wide
  confidence intervals; their false-negative gaps are not significant.
- **Hand-written templates:** the 12 identity-swap templates were written for
  this analysis. Other templates would change the exact numbers, though the
  ranking of the words should hold.
- **Single reader:** the manual review is one person's first pass over 100
  comments; categories such as `group_generalisation` are subjective.

## References

- Borkan, D., Dixon, L., Sorensen, J., Thain, N., Vasserman, L. (2019). *Nuanced
  Metrics for Measuring Unintended Bias with Real Data for Text
  Classification.* WWW '19 Companion. arXiv:1903.04561.
- Dixon, L., Li, J., Sorensen, J., Thain, N., Vasserman, L. (2018). *Measuring
  and Mitigating Unintended Bias in Text Classification.* AIES '18.
- Li, Q. et al. (2024). *Reference-free Hallucination Detection for Large
  Vision-Language Models.* Findings of EMNLP 2024 (base paper for the group
  project).
