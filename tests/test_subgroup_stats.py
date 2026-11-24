"""Checks for the bootstrap, weighted AUC and significance helpers."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from subgroup_analysis import error_rates
from subgroup_stats import (
    SortedAUC,
    bootstrap_subgroups,
    holm,
    percentile_ci,
    two_proportion_z,
)

Y = np.array([0, 0, 1, 1, 0, 0, 0, 0, 1, 1])
SCORES = np.array([0.7, 0.2, 0.9, 0.3, 0.1, 0.2, 0.6, 0.3, 0.8, 0.9])
MEMBER = np.array([True] * 4 + [False] * 6)


def test_sorted_auc_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    scores = np.round(rng.random(300), 1)  # rounding creates many ties
    mask = rng.random(300) < 0.7
    w = rng.integers(0, 4, (5, 300)).astype(float)
    got = SortedAUC(y, scores, mask)(w)
    for i in range(5):
        want = roc_auc_score(y[mask], scores[mask], sample_weight=w[i, mask])
        assert got[i] == pytest.approx(want)


def test_bootstrap_rates_match_resampled_rows():
    # Weighted counts must equal counting the resampled rows directly.
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(Y), len(Y))
    w = np.bincount(idx, minlength=len(Y))
    pred = (SCORES >= 0.5).astype(int)
    direct = error_rates(Y[idx][MEMBER[idx]], pred[idx][MEMBER[idx]])

    from subgroup_stats import _cell_masks, rates_from_counts
    cells = _cell_masks(Y, pred)
    counts = {c: np.array([float(w[cells[c] & MEMBER].sum())]) for c in cells}
    rates = rates_from_counts(counts)
    for k in ("fpr", "fnr", "precision", "positive_rate", "base_rate"):
        if np.isnan(direct[k]):
            assert np.isnan(rates[k][0])
        else:
            assert rates[k][0] == pytest.approx(direct[k])


def test_bootstrap_is_seeded_and_shaped():
    ids = {"g": MEMBER}
    a = bootstrap_subgroups(Y, SCORES, ids, ["g"], [0.5], n_resamples=60, seed=7)
    b = bootstrap_subgroups(Y, SCORES, ids, ["g"], [0.5], n_resamples=60, seed=7)
    fpr_a = a["rates"][0.5]["g"]["group"]["fpr"]
    assert fpr_a.shape == (60,)
    np.testing.assert_array_equal(fpr_a, b["rates"][0.5]["g"]["group"]["fpr"])
    assert a["auc"]["g"]["bpsn_auc"].shape == (60,)


def test_percentile_ci_ignores_nan():
    lo, hi = percentile_ci(np.r_[np.arange(101.0), np.nan], 0.9)
    assert (lo, hi) == pytest.approx((5.0, 95.0))


def test_two_proportion_z():
    # 30/100 vs 20/100: pooled p = 0.25, se = sqrt(0.25*0.75*0.02) = 0.0612
    z, p = two_proportion_z(30, 100, 20, 100)
    assert z == pytest.approx(0.1 / np.sqrt(0.25 * 0.75 * 0.02))
    assert p == pytest.approx(0.1025, abs=1e-3)


def test_holm():
    # sorted p: 0.01*3=0.03, 0.02*2=0.04, 0.04*1 -> max(0.04, 0.04)=0.04
    np.testing.assert_allclose(holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])
    assert holm([0.9, 0.8])[0] == 1.0
