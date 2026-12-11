#!/usr/bin/env python3
"""
Student 4 - subgroup calibration.

Reads the shared per-comment predictions, splits them into a calibration set
and a test set, measures calibration overall and per identity group, fits
three recalibration methods on the calibration set, and reports the effect on
the test set.

Outputs:
    artifacts/calibration_folds.parquet        id -> calib/test
    metrics/calibration.json                   every number below
    plots/calibration/reliability_overall.png
    plots/calibration/reliability_groups.png
    plots/calibration/monotone_collapse.png

Usage:
    python src/calibration.py [--preds PATH] [--label-threshold 0.6] [--boot 500]
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import roc_auc_score

MIN_GROUP = 500          # teammate's cut-off: smaller groups are too noisy
N_BINS = 10
CALIB_FRAC = 0.30
SEED = 42


# ----------------------------------------------------------------- metrics
def _edges(p: np.ndarray, bins: int) -> np.ndarray:
    """Equal-mass (quantile) bin edges."""
    e = np.quantile(p, np.linspace(0, 1, bins + 1))
    e[0], e[-1] = -1e-9, 1 + 1e-9
    return np.unique(e)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = N_BINS) -> list[dict]:
    idx = np.digitize(p, _edges(p, bins)[1:-1])
    out = []
    for b in np.unique(idx):
        m = idx == b
        out.append({"n": int(m.sum()), "mean_pred": float(p[m].mean()),
                    "observed": float(y[m].mean()),
                    "gap": float(p[m].mean() - y[m].mean())})
    return out


def ece_mce(p: np.ndarray, y: np.ndarray, bins: int = N_BINS) -> tuple[float, float]:
    rows = reliability(p, y, bins)
    n = len(p)
    ece = sum(r["n"] / n * abs(r["gap"]) for r in rows)
    mce = max(abs(r["gap"]) for r in rows)
    return float(ece), float(mce)


def brier_decomposition(p: np.ndarray, y: np.ndarray, bins: int = N_BINS) -> dict:
    """Murphy decomposition. Binned, so the parts carry a within-bin residual."""
    bs = float(np.mean((p - y) ** 2))
    ybar = float(y.mean())
    rows = reliability(p, y, bins)
    n = len(p)
    rel = sum(r["n"] / n * r["gap"] ** 2 for r in rows)
    res = sum(r["n"] / n * (r["observed"] - ybar) ** 2 for r in rows)
    unc = ybar * (1 - ybar)
    return {"brier": bs, "reliability": float(rel), "resolution": float(res),
            "uncertainty": float(unc), "residual": float(bs - (rel - res + unc)),
            "skill_score": float(1 - bs / unc) if unc > 0 else float("nan")}


def fast_ece(p: np.ndarray, y: np.ndarray, bins: int = N_BINS) -> float:
    """Vectorised equal-mass ECE, for the bootstrap inner loop."""
    e = np.quantile(p, np.linspace(0, 1, bins + 1))
    e[0], e[-1] = -np.inf, np.inf
    e = np.unique(e)
    idx = np.digitize(p, e[1:-1])
    nb = int(idx.max()) + 1
    cnt = np.bincount(idx, minlength=nb).astype(float)
    sp = np.bincount(idx, weights=p, minlength=nb)
    sy = np.bincount(idx, weights=y.astype(float), minlength=nb)
    m = cnt > 0
    gap = np.abs(sp[m] / cnt[m] - sy[m] / cnt[m])
    return float((cnt[m] / len(p) * gap).sum())


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjustment, matching Student 1's method."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    n, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, (n - i) * p)
        out[k] = min(1.0, running)
    return out


def bootstrap_ci(p, y, stat, n_boot: int, rng) -> tuple[float, float]:
    n = len(p)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        vals[i] = stat(p[s], y[s])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ----------------------------------------------------------------- fitting
def _sigmoid(v): return 1.0 / (1.0 + np.exp(-v))


def _nll(pr, y):
    pr = np.clip(pr, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr)))


def fit_temperature(z, y) -> float:
    return float(minimize_scalar(lambda t: _nll(_sigmoid(z / t), y),
                                 bounds=(0.05, 20), method="bounded").x)


def fit_platt(z, y) -> tuple[float, float]:
    r = minimize(lambda w: _nll(_sigmoid(w[0] * z + w[1]), y), [1.0, 0.0],
                 method="L-BFGS-B")
    return float(r.x[0]), float(r.x[1])


def fit_group_platt(z, y, G) -> np.ndarray:
    w0 = np.concatenate([[1.0, 0.0], np.zeros(G.shape[1])])
    r = minimize(lambda w: _nll(_sigmoid(w[0] * z + w[1] + G @ w[2:]), y), w0,
                 method="L-BFGS-B")
    return r.x


def group_vs_background(pt, yt, gmasks, n_boot, rng):
    """
    Is each group's ECE significantly worse than the rest of the test set?

    Group and background come from the SAME bootstrap resample, so the
    difference is paired. Two-sided bootstrap p-value, then Holm correction
    across the groups (the same procedure Student 1 used for error rates).
    """
    n = len(pt)
    names = list(gmasks)
    deltas = {g: np.empty(n_boot) for g in names}
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        ps, ys = pt[s], yt[s]
        for g in names:
            ms = gmasks[g][s]
            if ys[ms].sum() < 5 or ys[~ms].sum() < 5:
                deltas[g][i] = np.nan
                continue
            deltas[g][i] = fast_ece(ps[ms], ys[ms]) - fast_ece(ps[~ms], ys[~ms])

    out, pv = {}, {}
    for g in names:
        d = deltas[g][~np.isnan(deltas[g])]
        obs = fast_ece(pt[gmasks[g]], yt[gmasks[g]]) - \
              fast_ece(pt[~gmasks[g]], yt[~gmasks[g]])
        p_two = 2 * min((d <= 0).mean(), (d >= 0).mean())
        p_two = float(min(1.0, max(p_two, 1.0 / (len(d) + 1))))
        out[g] = {"ece_group": float(fast_ece(pt[gmasks[g]], yt[gmasks[g]])),
                  "ece_background": float(fast_ece(pt[~gmasks[g]], yt[~gmasks[g]])),
                  "delta": float(obs),
                  "delta_ci": [float(np.percentile(d, 2.5)),
                               float(np.percentile(d, 97.5))],
                  "p_raw": p_two}
        pv[g] = p_two
    for g, adj in holm(pv).items():
        out[g]["p_holm"] = adj
        out[g]["significant"] = bool(adj < 0.05)
    return out


def method_vs_method(pt_a, pt_b, yt, gmasks, n_boot, rng):
    """
    Per group: does method B beat method A? Paired on the same resample and on
    the same rows, so the only thing varying is the recalibration mapping.
    """
    n = len(yt)
    names = list(gmasks)
    deltas = {g: np.empty(n_boot) for g in names}
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        ya = yt[s]
        for g in names:
            ms = gmasks[g][s]
            if ya[ms].sum() < 5:
                deltas[g][i] = np.nan
                continue
            deltas[g][i] = fast_ece(pt_b[s][ms], ya[ms]) - \
                           fast_ece(pt_a[s][ms], ya[ms])
    out, pv = {}, {}
    for g in names:
        d = deltas[g][~np.isnan(deltas[g])]
        m = gmasks[g]
        a, b = fast_ece(pt_a[m], yt[m]), fast_ece(pt_b[m], yt[m])
        p_two = 2 * min((d <= 0).mean(), (d >= 0).mean())
        p_two = float(min(1.0, max(p_two, 1.0 / (len(d) + 1))))
        out[g] = {"ece_a": float(a), "ece_b": float(b), "delta": float(b - a),
                  "delta_ci": [float(np.percentile(d, 2.5)),
                               float(np.percentile(d, 97.5))],
                  "p_raw": p_two}
        pv[g] = p_two
    for g, adj in holm(pv).items():
        out[g]["p_holm"] = adj
        out[g]["significant"] = bool(adj < 0.05)
    return out


# ----------------------------------------------------------------- split
def make_folds(df, y, groups, rng) -> np.ndarray:
    """
    30/70 calibration/test split, stratified on (label, rarest group mentioned).
    Rarest-wins assignment keeps small groups proportionally represented on
    both sides, which a plain random split does not guarantee.
    """
    stratum = np.full(len(df), "none", dtype=object)
    for g in sorted(groups, key=lambda g: -int(df[g].sum())):   # rarest assigned last
        stratum[df[g].values] = g
    key = pd.Series([f"{a}|{b}" for a, b in zip(y, stratum)])
    fold = np.full(len(df), "test", dtype=object)
    for _, idx in key.groupby(key).groups.items():
        idx = np.asarray(idx)
        rng.shuffle(idx)
        fold[idx[: int(CALIB_FRAC * len(idx))]] = "calib"
    return fold


# ----------------------------------------------------------------- plots
def make_plots(p_raw, p_cal, y, df, groups, test, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#9AA5B1", lw=1, label="perfect")
    for p, lab, c in ((p_raw, "raw", "#B42318"), (p_cal, "after Platt", "#0F766E")):
        r = reliability(p[test], y[test])
        ax.plot([x["mean_pred"] for x in r], [x["observed"] for x in r],
                "o-", color=c, label=lab, ms=5)
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed frequency")
    ax.set_title("Reliability, test set"); ax.legend(); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(outdir / "reliability_overall.png", dpi=150)
    plt.close(fig)

    ncol = 4
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.1 * nrow),
                             sharex=True, sharey=True)
    for ax, g in zip(axes.ravel(), groups):
        m = df[g].values & test
        ax.plot([0, 1], [0, 1], "--", color="#CBD2D9", lw=1)
        for p, c in ((p_raw, "#B42318"), (p_cal, "#0F766E")):
            r = reliability(p[m], y[m])
            ax.plot([x["mean_pred"] for x in r], [x["observed"] for x in r],
                    "o-", color=c, ms=3, lw=1.2)
        ax.set_title(f"{g}  (n={int(m.sum())})", fontsize=8)
    for ax in axes.ravel()[len(groups):]:
        ax.axis("off")
    fig.suptitle("Reliability by identity group — raw (red) vs recalibrated (teal)",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(outdir / "reliability_groups.png", dpi=150)
    plt.close(fig)

    z = df.logit.values
    msp = np.maximum(p_raw, 1 - p_raw)
    s = np.random.default_rng(0).choice(len(z), 4000, replace=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(np.abs(z)[s], msp[s], s=3, alpha=.3, color="#0F766E")
    ax.set_xlabel("|logit margin|"); ax.set_ylabel("max softmax probability")
    ax.set_title("Two 'different' uncertainty measures\n(Spearman = 1.000)")
    fig.tight_layout(); fig.savefig(outdir / "monotone_collapse.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds",
                    default="artifacts/per_comment_predictions_4538.parquet")
    ap.add_argument("--label-threshold", type=float, default=0.6,
                    help="target >= this counts as toxic (0.6 = teammate's label, "
                         "0.5 = the label the model was trained on)")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    out = Path(args.outdir)
    df = pd.read_parquet(args.preds)
    rng = np.random.default_rng(SEED)

    ident = [c for c in df.columns if df[c].dtype == bool]
    groups = sorted([g for g in ident if df[g].sum() >= MIN_GROUP],
                    key=lambda g: -int(df[g].sum()))

    y = (df.target.values >= args.label_threshold).astype(int)
    p_raw = df.prob.values
    z = df.logit.values

    fold = make_folds(df, y, groups, rng)
    cal, test = fold == "calib", fold == "test"
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": df.id.values, "fold": fold}).to_parquet(
        out / "artifacts/calibration_folds.parquet", index=False)

    G = np.column_stack([df[g].values.astype(float) for g in groups])
    T = fit_temperature(z[cal], y[cal])
    a, b = fit_platt(z[cal], y[cal])
    wg = fit_group_platt(z[cal], y[cal], G[cal])

    methods = {
        "raw": p_raw,
        "temperature": _sigmoid(z / T),
        "platt": _sigmoid(a * z + b),
        "group_platt": _sigmoid(wg[0] * z + wg[1] + G @ wg[2:]),
    }

    report: dict = {
        "config": {"label_threshold": args.label_threshold, "bins": N_BINS,
                   "binning": "equal-mass", "min_group": MIN_GROUP,
                   "calib_frac": CALIB_FRAC, "seed": SEED, "n_boot": args.boot},
        "split": {"calib": int(cal.sum()), "test": int(test.sum()),
                  "base_rate_calib": float(y[cal].mean()),
                  "base_rate_test": float(y[test].mean())},
        "fitted": {"temperature": T, "platt_a": a, "platt_b": b,
                   "group_platt": {g: float(v) for g, v in zip(groups, wg[2:])}},
        "overall": {}, "per_group": {},
    }

    for name, p in methods.items():
        e, m = ece_mce(p[test], y[test])
        d = brier_decomposition(p[test], y[test])
        report["overall"][name] = {
            "ece": e, "mce": m, **d,
            "auc": float(roc_auc_score(y[test], p[test])),
            "reliability_table": reliability(p[test], y[test]),
        }

    ece_only = lambda pp, yy: ece_mce(pp, yy)[0]
    for g in groups:
        m = df[g].values & test
        if y[m].sum() < 10:
            continue
        entry = {"n": int(m.sum()), "base_rate": float(y[m].mean())}
        for name, p in methods.items():
            e, mc = ece_mce(p[m], y[m])
            lo, hi = bootstrap_ci(p[m], y[m], ece_only, args.boot, rng)
            entry[name] = {"ece": e, "ece_ci": [lo, hi], "mce": mc,
                           **brier_decomposition(p[m], y[m])}
        report["per_group"][g] = entry

    # Is each group significantly worse calibrated than the rest of the data?
    pt, yt = p_raw[test], y[test]
    gmasks = {g: df[g].values[test] for g in groups}
    report["significance_raw"] = group_vs_background(pt, yt, gmasks, args.boot, rng)

    # Does group-aware Platt actually beat plain Platt, group by group?
    report["group_platt_vs_platt"] = method_vs_method(
        methods["platt"][test], methods["group_platt"][test], yt, gmasks,
        args.boot, rng)

    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "metrics/calibration.json").write_text(json.dumps(report, indent=2))
    make_plots(p_raw, methods["platt"], y, df, groups, test,
               out / "plots/calibration")

    o = report["overall"]
    print(f"label target>={args.label_threshold}   calib {cal.sum()} / test {test.sum()}")
    print(f"fitted: T={T:.3f}   Platt a={a:.3f} b={b:.3f}")
    print(f"\n{'method':<14}{'ECE':>9}{'MCE':>9}{'Brier':>9}{'AUC':>11}")
    for k in methods:
        print(f"{k:<14}{o[k]['ece']:>9.4f}{o[k]['mce']:>9.4f}"
              f"{o[k]['brier']:>9.4f}{o[k]['auc']:>11.6f}")
    print(f"\nECE vs the rest of the test set (raw scores), Holm-corrected")
    print(f"{'group':<34}{'group':>8}{'rest':>8}{'delta':>9}{'95% CI':>18}{'p_holm':>9}")
    sig = report["significance_raw"]
    for g in sorted(sig, key=lambda g: -sig[g]["delta"]):
        s = sig[g]
        star = " *" if s["significant"] else "  "
        ci = f"[{s['delta_ci'][0]:+.3f},{s['delta_ci'][1]:+.3f}]"
        print(f"{g:<34}{s['ece_group']:>8.4f}{s['ece_background']:>8.4f}"
              f"{s['delta']:>+9.4f}{ci:>18}{s['p_holm']:>8.4f}{star}")

    print(f"\ngroup-aware Platt vs plain Platt, per group")
    print(f"{'group':<34}{'platt':>8}{'group':>8}{'delta':>9}{'95% CI':>18}{'p_holm':>9}")
    cmp = report["group_platt_vs_platt"]
    for g in sorted(cmp, key=lambda g: cmp[g]["delta"]):
        s = cmp[g]
        star = " *" if s["significant"] else "  "
        ci = f"[{s['delta_ci'][0]:+.3f},{s['delta_ci'][1]:+.3f}]"
        print(f"{g:<34}{s['ece_a']:>8.4f}{s['ece_b']:>8.4f}"
              f"{s['delta']:>+9.4f}{ci:>18}{s['p_holm']:>8.4f}{star}")

    print("\nwrote metrics/calibration.json and plots/calibration/")


if __name__ == "__main__":
    main()