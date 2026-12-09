"""Hand-counted fixtures for the subgroup error-rate analysis."""
import math

import numpy as np
import pytest

from subgroup_analysis import (
    error_rates,
    error_types,
    subgroup_error_table,
    threshold_tag,
)

#                 --- subgroup (4) ---  ----- background (6) -----
Y = np.array([0, 0, 1, 1,               0, 0, 0, 0, 1, 1])
SCORES = np.array([0.7, 0.2, 0.9, 0.3,  0.1, 0.2, 0.6, 0.3, 0.8, 0.9])
MEMBER = np.array([True] * 4 + [False] * 6)


def test_error_rates_counts():
    r = error_rates([0, 0, 1, 1], [1, 0, 1, 0])
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 1)
    assert r["fpr"] == pytest.approx(0.5)
    assert r["fnr"] == pytest.approx(0.5)
    assert r["precision"] == pytest.approx(0.5)
    assert r["positive_rate"] == pytest.approx(0.5)
    assert r["base_rate"] == pytest.approx(0.5)


def test_error_rates_undefined_is_nan():
    # No positives: FNR undefined; no predicted positives: precision undefined.
    r = error_rates([0, 0], [0, 0])
    assert math.isnan(r["fnr"])
    assert math.isnan(r["precision"])
    assert r["fpr"] == 0.0


def test_error_types():
    assert list(error_types([1, 0, 1, 0], [1, 1, 0, 0])) == ["TP", "FP", "FN", "TN"]


def test_subgroup_vs_background_gaps():
    table = subgroup_error_table(Y, SCORES, {"g": MEMBER}, threshold=0.5, min_subgroup_size=1)
    row = table["subgroups"]["g"]
    # subgroup: negatives 0.7 (FP), 0.2 (TN); positives 0.9 (TP), 0.3 (FN)
    assert row["group"]["fpr"] == pytest.approx(1 / 2)
    assert row["group"]["fnr"] == pytest.approx(1 / 2)
    # background: negatives 0.1, 0.2, 0.6 (FP), 0.3; positives 0.8, 0.9 both TP
    assert row["background"]["fpr"] == pytest.approx(1 / 4)
    assert row["background"]["fnr"] == pytest.approx(0.0)
    assert row["gap"]["fpr"] == pytest.approx(0.25)
    assert row["gap"]["fnr"] == pytest.approx(0.5)
    assert table["equalized_odds_difference"] == pytest.approx(0.5)
    assert table["equalized_odds_worst_group"] == "g"
    assert table["overall"]["n"] == 10


def test_threshold_changes_predictions():
    # At 0.65 the background 0.6 comment is no longer a false positive.
    table = subgroup_error_table(Y, SCORES, {"g": MEMBER}, threshold=0.65, min_subgroup_size=1)
    assert table["subgroups"]["g"]["background"]["fpr"] == 0.0


def test_small_groups_excluded():
    table = subgroup_error_table(Y, SCORES, {"g": MEMBER}, threshold=0.5, min_subgroup_size=5)
    assert table["subgroups"] == {}
    assert table["excluded_subgroups"] == {"g": 4}
    assert table["equalized_odds_worst_group"] is None


def test_threshold_tag():
    assert threshold_tag(0.5) == "050"
    assert threshold_tag(0.5800000000000001) == "058"
