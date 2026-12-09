"""Figures for the subgroup analysis (written to plots/)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = {
    "homosexual_gay_or_lesbian": "gay / lesbian",
    "psychiatric_or_mental_illness": "mental illness",
}
GROUP_COLOR = "#c0504d"
BACKGROUND_COLOR = "#7f7f7f"


def _label(name):
    return LABELS.get(name, name.replace("_", " "))


def error_rate_bars(table, path):
    """FPR and FNR per group with bootstrap CIs; background as a grey tick."""
    rows = sorted(table["subgroups"].items(), key=lambda kv: kv[1]["group"]["fpr"])
    names = [_label(n) for n, _ in rows]
    y = np.arange(len(rows))

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(rows) + 1.6), sharey=True)
    for ax, key, title in (
        (axes[0], "fpr", "False positive rate\n(non-toxic comments flagged toxic)"),
        (axes[1], "fnr", "False negative rate\n(toxic comments missed)"),
    ):
        vals = np.array([r["group"][key] for _, r in rows])
        ci = np.array([r["ci"]["group"][key] for _, r in rows])
        bg = np.array([r["background"][key] for _, r in rows])
        sig = [r["tests"][key]["significant"] for _, r in rows]
        colors = [GROUP_COLOR if s else "#e6b8b7" for s in sig]
        ax.barh(y, vals, color=colors, height=0.65,
                xerr=[vals - ci[:, 0], ci[:, 1] - vals], error_kw={"elinewidth": 1, "capsize": 2})
        ax.scatter(bg, y, marker="|", s=220, color=BACKGROUND_COLOR, linewidths=2, zorder=3,
                   label="background (comments not mentioning the group)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, names)
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle(
        f"Error rates by identity group, threshold {table['threshold']:.2f} "
        "(95% bootstrap CI; pale bar = gap not significant after Holm correction)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def auc_heatmap(aucs, path):
    rows = sorted(aucs.items(), key=lambda kv: kv[1]["bpsn_auc"])
    keys = ("subgroup_auc", "bpsn_auc", "bnsp_auc")
    data = np.array([[r[k] for k in keys] for _, r in rows])

    fig, ax = plt.subplots(figsize=(5.2, 0.4 * len(rows) + 1.4))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0.7, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(keys)), ["Subgroup AUC", "BPSN AUC", "BNSP AUC"])
    ax.set_yticks(range(len(rows)), [_label(n) for n, _ in rows])
    for i in range(len(rows)):
        for j in range(len(keys)):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.05)
    ax.set_title("Threshold-free bias AUCs (lower = more bias)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_distributions(per_comment, groups, thresholds, path):
    """Predicted probability per group, split by true label."""
    order = sorted(groups, key=lambda g: per_comment.loc[per_comment[g] & (per_comment.label == 0), "prob"].median())
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(groups) + 1.8), sharey=True)
    for ax, label, title in (
        (axes[0], 0, "Non-toxic comments\n(higher = more false positives)"),
        (axes[1], 1, "Toxic comments\n(lower = more false negatives)"),
    ):
        subset = per_comment[per_comment.label == label]
        data = [subset.loc[subset[g], "prob"].to_numpy() for g in order]
        data.append(subset["prob"].to_numpy())
        bp = ax.boxplot(data, vert=False, showfliers=False, widths=0.6, patch_artist=True)
        for patch in bp["boxes"][:-1]:
            patch.set_facecolor("#f2dcdb")
        bp["boxes"][-1].set_facecolor("#d9d9d9")
        for t in thresholds:
            ax.axvline(t, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("predicted toxicity probability")
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(1, len(order) + 2), [_label(g) for g in order] + ["all comments"])
    fig.suptitle("Score distributions by identity group (dashed = decision thresholds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_all(result, tables, per_comment, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for table in tables:
        p = out_dir / f"error_rates_t{round(table['threshold'] * 100):03d}.png"
        error_rate_bars(table, p)
        written.append(p)
    p = out_dir / "bias_auc_heatmap.png"
    auc_heatmap(result["auc"], p)
    written.append(p)
    p = out_dir / "score_distributions.png"
    score_distributions(per_comment, list(result["auc"]), [t["threshold"] for t in tables], p)
    written.append(p)
    return written
