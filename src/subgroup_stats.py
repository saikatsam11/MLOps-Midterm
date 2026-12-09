"""Uncertainty and significance for the per-group error rates.

Bootstrap: resample the whole hold-out with replacement. Each resample is a
vector of row weights (how many times each row was drawn), so confusion counts
are a matrix product and AUCs are weighted rank sums. Group sizes vary between
resamples, as they would with a fresh sample, and a group's gap and its
background come from the same resample.
"""
import numpy as np
from scipy import sparse
from scipy.stats import norm

CELLS = ("tp", "fp", "fn", "tn")


def bootstrap_weights(n, n_resamples, rng, chunk=50):
    """Yield (chunk, n) arrays of bootstrap row counts."""
    done = 0
    while done < n_resamples:
        b = min(chunk, n_resamples - done)
        w = np.empty((b, n), dtype=np.float64)
        for i in range(b):
            w[i] = np.bincount(rng.integers(0, n, n), minlength=n)
        done += b
        yield w


def _cell_masks(y, pred):
    return {
        "tp": (y == 1) & (pred == 1),
        "fp": (y == 0) & (pred == 1),
        "fn": (y == 1) & (pred == 0),
        "tn": (y == 0) & (pred == 0),
    }


def rates_from_counts(c):
    """Same rates as subgroup_analysis.error_rates, on (possibly weighted) count arrays."""
    with np.errstate(divide="ignore", invalid="ignore"):
        n = c["tp"] + c["fp"] + c["fn"] + c["tn"]
        return {
            "fpr": c["fp"] / (c["fp"] + c["tn"]),
            "fnr": c["fn"] / (c["fn"] + c["tp"]),
            "precision": c["tp"] / (c["tp"] + c["fp"]),
            "positive_rate": (c["tp"] + c["fp"]) / n,
            "base_rate": (c["tp"] + c["fn"]) / n,
        }


class SortedAUC:
    """AUC of fixed scores under many row weightings.

    Sorts once; each weighting then costs O(n). Ties count half, as in
    sklearn's roc_auc_score.
    """

    def __init__(self, y, scores, mask):
        idx = np.flatnonzero(mask)
        order = idx[np.argsort(scores[idx], kind="mergesort")]
        s = scores[order]
        self.order = order
        self.neg = (y[order] == 0).astype(np.float64)
        self.pos = 1.0 - self.neg
        self.starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]

    def __call__(self, w):
        """w: (b, n) weights -> (b,) AUCs."""
        w = w[:, self.order]
        neg = np.add.reduceat(w * self.neg, self.starts, axis=1)
        pos = np.add.reduceat(w * self.pos, self.starts, axis=1)
        below = np.cumsum(neg, axis=1) - neg
        with np.errstate(divide="ignore", invalid="ignore"):
            return (pos * (below + 0.5 * neg)).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))


def bootstrap_subgroups(y, scores, identities, groups, thresholds, n_resamples, seed):
    """Bootstrap distributions per threshold and group.

    Returns {"rates": {t: {group: {"group": {rate: arr}, "background": {...}}}},
             "auc": {group: {"subgroup_auc": arr, "bpsn_auc": arr, "bnsp_auc": arr}}}
    """
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    n = len(y)

    # One indicator column per (threshold, group, side, cell).
    columns, keys = [], []
    for t in thresholds:
        cells = _cell_masks(y, (scores >= t).astype(int))
        for g in groups:
            member = np.asarray(identities[g], dtype=bool)
            for side, m in (("group", member), ("background", ~member)):
                for cell in CELLS:
                    columns.append(cells[cell] & m)
                    keys.append((t, g, side, cell))
    indicators = sparse.csc_matrix(np.column_stack(columns).astype(np.float64))

    auc_fns = {}
    for g in groups:
        member = np.asarray(identities[g], dtype=bool)
        auc_fns[g] = {
            "subgroup_auc": SortedAUC(y, scores, member),
            "bpsn_auc": SortedAUC(y, scores, (member & (y == 0)) | (~member & (y == 1))),
            "bnsp_auc": SortedAUC(y, scores, (member & (y == 1)) | (~member & (y == 0))),
        }

    counts, aucs = [], {g: {k: [] for k in auc_fns[g]} for g in groups}
    rng = np.random.default_rng(seed)
    for w in bootstrap_weights(n, n_resamples, rng):
        counts.append(np.asarray((indicators.T @ w.T).T))
        for g in groups:
            for k, fn in auc_fns[g].items():
                aucs[g][k].append(fn(w))
    counts = np.vstack(counts)

    by_key = {key: counts[:, j] for j, key in enumerate(keys)}
    rates = {}
    for t in thresholds:
        rates[t] = {}
        for g in groups:
            rates[t][g] = {
                side: rates_from_counts({c: by_key[(t, g, side, c)] for c in CELLS})
                for side in ("group", "background")
            }
    auc = {g: {k: np.concatenate(v) for k, v in d.items()} for g, d in aucs.items()}
    return {"rates": rates, "auc": auc}


def percentile_ci(samples, confidence):
    lo = (1 - confidence) / 2 * 100
    a, b = np.nanpercentile(samples, [lo, 100 - lo])
    return [float(a), float(b)]


def two_proportion_z(x1, n1, x2, n2):
    """Two-sided z-test that x1/n1 == x2/n2 (pooled variance). Returns (z, p)."""
    if min(n1, n2) == 0:
        return float("nan"), float("nan")
    p_pool = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (x1 / n1 - x2 / n2) / se
    return float(z), float(2 * norm.sf(abs(z)))


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted
