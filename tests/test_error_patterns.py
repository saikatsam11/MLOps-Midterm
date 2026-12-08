"""Small fixtures for the error-pattern analyses (no trained model needed)."""
import numpy as np
import pandas as pd
import pytest

from error_patterns import (
    attach_labels,
    review_summary,
    contains_term,
    false_positive_targets,
    identity_count_effect,
    identity_swap,
    label_strictness,
    review_sample,
)


def test_contains_term_is_whole_word_and_case_insensitive():
    texts = ["Black lives", "a blacksmith", "the BLACK cat.", "jewish", "jew."]
    assert contains_term(texts, "black").tolist() == [True, False, True, False, False]
    assert contains_term(texts, "jew").tolist() == [False, False, False, False, True]


class StubModel:
    """Probability 0.9 if the sentence contains 'bad', else 0.1."""

    def probs(self, texts):
        return np.array([0.9 if "bad" in t else 0.1 for t in texts])

    def logits(self, texts):
        p = self.probs(texts)
        return np.log(p / (1 - p))


def test_identity_swap_flags_only_the_biased_term():
    out = identity_swap(StubModel(), ["I am {}.", "{} people"], ["bad", "fine"], ["tall"], [0.5])
    assert out["terms"]["bad"]["flagged_at_0.50"] == 1.0
    assert out["terms"]["fine"]["flagged_at_0.50"] == 0.0
    assert out["terms"]["tall"]["kind"] == "control"
    assert out["terms"]["bad"]["mean_logit_vs_control"] == pytest.approx(np.log(9) - np.log(1 / 9))
    assert out["example_highest"]["prob"] == pytest.approx(0.9)


DF = pd.DataFrame({
    #        group g (4 rows)            background (4 rows)
    "target": [0.0, 0.3, 0.55, 0.9,      0.0, 0.0, 0.45, 0.7],
    "label":  [0, 0, 0, 1,               0, 0, 0, 1],
    "pred":   [1, 1, 1, 1,               0, 1, 1, 1],
    "error":  ["FP", "FP", "FP", "TP",   "TN", "FP", "FP", "TP"],
    "g":      [True] * 4 + [False] * 4,
    "h":      [True, False] * 4,
})


def test_label_strictness_rules():
    out = label_strictness(DF, ["g"], "pred", {"0.6": 0.6, "0.5": 0.5, "zero": 0})
    # target < 0.6: group negatives 3, all flagged; background 3, 2 flagged
    assert out["0.6"]["groups"]["g"]["gap"] == pytest.approx(1 - 2 / 3)
    # target < 0.5: group 2 of 2; background 2 of 3
    assert out["0.5"]["groups"]["g"]["fpr"] == pytest.approx(1.0)
    assert out["0.5"]["n_negatives"] == 5
    # target == 0: group 1 of 1; background 1 of 2
    assert out["zero"]["groups"]["g"]["background_fpr"] == pytest.approx(0.5)


def test_false_positive_targets():
    out = false_positive_targets(DF, ["g"], "error", [0, 0.2, 0.4, 0.6])
    r = out["g"]
    assert r["n_fp"] == 3
    assert r["share_target_zero"] == pytest.approx(1 / 3)
    assert r["share_by_target"] == pytest.approx({"0-0.2": 1 / 3, "0.2-0.4": 1 / 3, "0.4-0.6": 1 / 3})


def test_identity_count_effect():
    out = identity_count_effect(DF, ["g", "h"], "pred")
    # negatives with 2 identities: rows 0, 2 -> both flagged
    assert out["2"] == {"n_neg": 2, "fpr": 1.0}
    # negatives with 0 identities: rows 5, 7? row 7 is toxic -> only row 5
    assert out["0"] == {"n_neg": 1, "fpr": 1.0}
    assert out["3+"]["n_neg"] == 0


def test_review_sample_takes_only_group_false_positives():
    df = DF.assign(id=range(len(DF)), prob=0.7, comment_text="x")
    out = review_sample(df, ["g"], "error", per_group=2, seed=0)
    assert len(out) == 2
    assert set(out.id) <= {0, 1, 2}
    assert list(out.columns[-2:]) == ["category", "notes"]


LABELS = pd.DataFrame({
    "id": [1, 1, 2, 3],
    "group": ["g", "h", "g", "g"],
    "category": ["sarcasm", "doubtful_label", "identity_mention", ""],
    "notes": ["a", "b", "c", ""],
})


def test_attach_labels_matches_id_and_group():
    sample = pd.DataFrame({"id": [1, 1, 9], "group": ["g", "h", "g"], "category": "", "notes": ""})
    out = attach_labels(sample, LABELS)
    assert out.category.tolist() == ["sarcasm", "doubtful_label", ""]


def test_review_summary_skips_unlabelled_rows():
    out = review_summary(LABELS, ["sarcasm", "identity_mention"])
    assert out["n_reviewed"] == 3
    assert out["share_harmless"] == pytest.approx(2 / 3)
    assert out["counts_by_group"]["g"] == {"doubtful_label": 0, "identity_mention": 1, "sarcasm": 1}
