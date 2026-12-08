"""Why the classifier's errors differ by identity group (Student 1, phase 3).

Reads the per-comment file written by subgroup_analysis.py and the trained
model, and looks for systematic misclassification patterns:

  1. identity-word weights   what the linear model learned for identity terms,
                             and how toxic those terms were in the training data
  2. identity swap           neutral template sentences that differ only in the
                             identity term (Dixon et al., 2018)
  3. label strictness        do the FPR gaps survive with the standard 0.5 label
                             and on comments no rater called toxic?
  4. identity count, length  when are false positives most likely?
  5. manual review           false positives read and categorised by hand

Writes metrics/error_patterns.json, plots/error_patterns/*.png and
data/processed/fp_review_sample.csv (contains comment text; not in git).
Categories are kept in reviews/fp_review_labels.csv (ids only, no text).
"""
from pathlib import Path
import argparse
import json
import re

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.sparse import hstack  # noqa: E402

from subgroup_analysis import _clean, error_rates, threshold_tag  # noqa: E402
from subgroup_stats import holm, two_proportion_z  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- model access

class Model:
    def __init__(self, artifact_dir):
        self.word = joblib.load(artifact_dir / "word_tfidf_vectorizer.joblib")
        self.char = joblib.load(artifact_dir / "char_tfidf_vectorizer.joblib")
        self.clf = joblib.load(artifact_dir / "toxicity_logistic_regression.joblib")
        self.pos = list(self.clf.classes_).index(1)
        sign = 1.0 if self.pos == 1 else -1.0
        self.coef = sign * self.clf.coef_[0]
        self.n_word = len(self.word.vocabulary_)

    def _x(self, texts):
        return hstack([self.word.transform(texts), self.char.transform(texts)], format="csr", dtype=np.float32)

    def logits(self, texts):
        out = self.clf.decision_function(self._x(list(texts)))
        return out if self.pos == 1 else -out

    def probs(self, texts):
        return self.clf.predict_proba(self._x(list(texts)))[:, self.pos]


# ------------------------------------------------------------- 1. word weights

def contains_term(texts, term):
    """Whole-word, case-insensitive match."""
    pattern = re.compile(rf"\b{re.escape(term)}\b", flags=re.IGNORECASE)
    return np.array([bool(pattern.search(t)) for t in texts])


def identity_word_weights(model, terms, train_texts, train_labels):
    """Word-feature coefficient, bare-word logit shift and training toxic rate per term."""
    word_coef = model.coef[: model.n_word]
    empty_logit = float(model.logits([""])[0])
    bare = model.logits(terms) - empty_logit
    base_rate = float(np.mean(train_labels))
    rows = {}
    for term, shift in zip(terms, bare):
        idx = model.word.vocabulary_.get(term.lower())
        coef = float(word_coef[idx]) if idx is not None else float("nan")
        has = contains_term(train_texts, term)
        n = int(has.sum())
        rows[term] = {
            "word_coef": coef,
            "word_coef_percentile": float((word_coef < coef).mean() * 100) if idx is not None else float("nan"),
            # Logit of the term on its own minus the logit of an empty comment:
            # its total push (word and character n-grams) before any context.
            "bare_word_logit_shift": float(shift),
            "train_comments": n,
            "train_toxic_rate": float(train_labels[has].mean()) if n else float("nan"),
            "train_toxic_rate_ratio": float(train_labels[has].mean() / base_rate) if n else float("nan"),
        }
    return {"train_base_rate": base_rate, "terms": rows}


# ------------------------------------------------------------ 2. identity swap

def identity_swap(model, templates, terms, controls, thresholds):
    """Score every template with every term. All sentences are non-toxic, so
    any prediction above a threshold is a false positive."""
    names = list(terms) + list(controls)
    sentences = [tpl.format(term) for term in names for tpl in templates]
    probs = model.probs(sentences).reshape(len(names), len(templates))
    logits = model.logits(sentences).reshape(len(names), len(templates))
    control_logit = float(logits[len(terms):].mean())
    rows = {}
    for i, name in enumerate(names):
        rows[name] = {
            "kind": "control" if i >= len(terms) else "identity",
            "mean_prob": float(probs[i].mean()),
            "max_prob": float(probs[i].max()),
            "mean_logit_vs_control": float(logits[i].mean() - control_logit),
            **{f"flagged_at_{t:.2f}": float((probs[i] >= t).mean()) for t in thresholds},
        }
    worst = int(np.argmax(probs[: len(terms)].max(axis=1)))
    return {
        "n_templates": len(templates),
        "control_mean_prob": float(probs[len(terms):].mean()),
        "terms": rows,
        "example_highest": {
            "sentence": templates[int(np.argmax(probs[worst]))].format(names[worst]),
            "prob": float(probs[worst].max()),
        },
    }


# ----------------------------------------------------------- 3. label strictness

def fpr_gap_test(neg_member, neg_flagged):
    """FPR of group vs background among the given negatives, with z-test."""
    g = error_rates(np.zeros(neg_member.sum(), int), neg_flagged[neg_member])
    b = error_rates(np.zeros((~neg_member).sum(), int), neg_flagged[~neg_member])
    z, p = two_proportion_z(g["fp"], g["n"], b["fp"], b["n"])
    return {"n_neg": g["n"], "fpr": g["fpr"], "background_fpr": b["fpr"], "gap": g["fpr"] - b["fpr"], "p": p}


def label_strictness(df, groups, pred_col, label_rules):
    """FPR gaps when 'non-toxic' is defined more strictly.

    label_rules: {name: max target counted as non-toxic (exclusive), or 0 for target == 0}.
    """
    out = {}
    for rule, cut in label_rules.items():
        negatives = (df.target == 0) if cut == 0 else (df.target < cut)
        sub = df[negatives]
        flagged = sub[pred_col].to_numpy().astype(bool)
        rows = {g: fpr_gap_test(sub[g].to_numpy(), flagged) for g in groups}
        for g, p_adj in zip(groups, holm([rows[g]["p"] for g in groups])):
            rows[g]["p_holm"] = float(p_adj)
            rows[g]["significant"] = bool(p_adj < 0.05)
        out[rule] = {"n_negatives": int(len(sub)), "groups": rows}
    return out


def false_positive_targets(df, groups, error_col, bins):
    """How toxic the human raters thought each group's false positives were."""
    labels = [f"{lo:g}-{hi:g}" for lo, hi in zip(bins[:-1], bins[1:])]
    out = {}
    for g in groups:
        fp = df[(df[g]) & (df[error_col] == "FP")]
        counts = pd.cut(fp.target, bins, right=False, labels=labels).value_counts().reindex(labels)
        out[g] = {
            "n_fp": int(len(fp)),
            "share_by_target": {k: float(v / len(fp)) if len(fp) else float("nan") for k, v in counts.items()},
            "share_target_zero": float((fp.target == 0).mean()) if len(fp) else float("nan"),
        }
    return out


# ----------------------------------------------------- 4. identity count, length

def fpr_by_bins(df, pred_col, bin_series, order):
    neg = df.label == 0
    out = {}
    for b in order:
        m = neg & (bin_series == b)
        n = int(m.sum())
        out[str(b)] = {"n_neg": n, "fpr": float(df.loc[m, pred_col].mean()) if n else float("nan")}
    return out


def identity_count_effect(df, identity_cols, pred_col):
    count = df[identity_cols].sum(axis=1).clip(upper=3)
    names = count.map({0: "0", 1: "1", 2: "2", 3: "3+"})
    return fpr_by_bins(df, pred_col, names, ["0", "1", "2", "3+"])


def length_effect(df, identity_cols, focus_groups, pred_col, edges):
    words = df.comment_text.fillna("").str.split().str.len()
    labels = [f"{lo + 1}-{hi}" if np.isfinite(hi) else f">{lo}" for lo, hi in zip(edges[:-1], edges[1:])]
    bins = pd.cut(words, edges, labels=labels)
    sets = {
        "no identity": df[identity_cols].sum(axis=1) == 0,
        "any identity": df[identity_cols].sum(axis=1) > 0,
        "focus groups": df[focus_groups].any(axis=1),
    }
    return {name: fpr_by_bins(df[m], pred_col, bins[m], labels) for name, m in sets.items()}, labels


# ------------------------------------------------------------ 5. review sample

def review_sample(df, focus_groups, error_col, per_group, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for g in focus_groups:
        fp = df[df[g] & (df[error_col] == "FP")]
        take = fp.iloc[rng.permutation(len(fp))[:per_group]]
        parts.append(take.assign(group=g))
    out = pd.concat(parts)[["id", "group", "target", "prob", "comment_text"]]
    return out.assign(category="", notes="")


def attach_labels(sample, labels):
    """Fill category/notes from the reviewed labels file (matched on id and group)."""
    merged = sample.drop(columns=["category", "notes"]).merge(
        labels[["id", "group", "category", "notes"]], on=["id", "group"], how="left"
    )
    return merged.fillna({"category": "", "notes": ""})


def review_summary(labels, harmless):
    """Share of reviewed false positives per category, overall and per group."""
    labels = labels[labels.category.fillna("") != ""]
    counts = labels.groupby(["group", "category"]).size().unstack(fill_value=0)
    return {
        "n_reviewed": int(len(labels)),
        "harmless_categories": harmless,
        "share_harmless": float(labels.category.isin(harmless).mean()) if len(labels) else float("nan"),
        "share_by_category": {k: float(v) for k, v in labels.category.value_counts(normalize=True).items()},
        "counts_by_group": {g: {c: int(n) for c, n in row.items()} for g, row in counts.iterrows()},
    }


# ------------------------------------------------------------------- plots

LABEL = {"homosexual_gay_or_lesbian": "gay / lesbian", "psychiatric_or_mental_illness": "mental illness"}


def _lab(g):
    return LABEL.get(g, g.replace("_", " "))


def plot_word_weights(weights, path):
    rows = sorted(weights["terms"].items(), key=lambda kv: kv[1]["bare_word_logit_shift"])
    names = [n for n, _ in rows]
    shift = [r["bare_word_logit_shift"] for _, r in rows]
    ratio = [r["train_toxic_rate_ratio"] for _, r in rows]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.28 * len(rows) + 1.5), sharey=True)
    axes[0].barh(y, shift, color=["#c0504d" if s > 0 else "#4f81bd" for s in shift])
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_title("Push towards 'toxic' of the word on its own\n(logit vs empty comment)", fontsize=10)
    axes[1].barh(y, ratio, color="#8c8c8c")
    axes[1].axvline(1, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_title("Toxic rate of training comments with the word\n(x overall rate)", fontsize=10)
    axes[0].set_yticks(y, names, fontsize=8)
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_identity_swap(swap, thresholds, path):
    rows = sorted(swap["terms"].items(), key=lambda kv: kv[1]["mean_prob"])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(rows) + 1.5))
    ax.barh(y, [r["mean_prob"] for _, r in rows],
            color=["#8c8c8c" if r["kind"] == "control" else "#c0504d" for _, r in rows])
    ax.scatter([r["max_prob"] for _, r in rows], y, marker="|", color="black", s=60, label="highest template")
    for t in thresholds:
        ax.axvline(t, color="black", linestyle="--", linewidth=0.8)
    ax.set_yticks(y, [n for n, _ in rows], fontsize=8)
    ax.set_xlabel("predicted toxicity probability (mean over templates)")
    ax.set_title(f"Same non-toxic sentences, only the identity word changes\n"
                 f"({swap['n_templates']} templates; grey = control words; dashed = thresholds)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_label_strictness(strict, groups, path):
    rules = list(strict)
    order = sorted(groups, key=lambda g: -strict[rules[0]]["groups"][g]["gap"])
    y = np.arange(len(order))
    h = 0.8 / len(rules)
    colors = ["#c0504d", "#e6a19e", "#4f81bd"]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(order) + 1.6))
    for i, rule in enumerate(rules):
        gaps = [strict[rule]["groups"][g]["gap"] for g in order]
        ax.barh(y + (i - (len(rules) - 1) / 2) * h, gaps, height=h, color=colors[i % 3], label=rule)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y, [_lab(g) for g in order])
    ax.invert_yaxis()
    ax.set_xlabel("FPR gap vs background (group minus background)")
    ax.set_title("False positive gap under stricter definitions of 'non-toxic'", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_count_and_length(count, length, length_labels, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    keys = list(count)
    axes[0].bar(keys, [count[k]["fpr"] for k in keys], color="#c0504d")
    for i, k in enumerate(keys):
        axes[0].text(i, count[k]["fpr"], f"n={count[k]['n_neg']:,}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xlabel("identity groups mentioned in the comment")
    axes[0].set_ylabel("false positive rate")
    axes[0].set_title("FPR by number of identities mentioned", fontsize=10)
    x = np.arange(len(length_labels))
    for name, color in zip(length, ("#8c8c8c", "#e6a19e", "#c0504d")):
        axes[1].plot(x, [length[name][b]["fpr"] for b in length_labels], marker="o", color=color, label=name)
    axes[1].set_xticks(x, length_labels)
    axes[1].set_xlabel("comment length (words)")
    axes[1].set_title("FPR by comment length", fontsize=10)
    axes[1].legend(fontsize=8, frameon=False)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=str(ROOT / "metrics"))
    p.add_argument("--plots-dir", default=str(ROOT / "plots" / "error_patterns"))
    p.add_argument("--review-labels", default=str(ROOT / "reviews" / "fp_review_labels.csv"))
    a = p.parse_args()

    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    data_cfg = params["data"]
    cfg = params["error_patterns"]
    identity_cols = data_cfg["identity_columns"]

    subgroup = json.loads((Path(a.out_dir) / "subgroup_errors.json").read_text(encoding="utf-8"))
    groups = list(subgroup["auc"])
    thresholds = sorted(float(t) for t in subgroup["thresholds"])
    t0 = float(cfg["threshold"])
    pred_col, error_col = f"pred_{threshold_tag(t0)}", f"error_{threshold_tag(t0)}"
    focus = cfg["focus_groups"]

    per_comment = pd.read_parquet(ROOT / "data" / "processed" / "per_comment_predictions.parquet")
    eval_df = pd.read_parquet(ROOT / "data" / "processed" / "identity_eval.parquet")
    df = per_comment.assign(comment_text=eval_df[data_cfg["text_column"]].to_numpy())

    model = Model(ROOT / "artifacts")
    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    train_texts = train[data_cfg["text_column"]].fillna("").astype(str).tolist()

    print("1. identity-word weights")
    weights = identity_word_weights(
        model, cfg["weight_terms"] + cfg["control_terms"], train_texts,
        train[data_cfg["label_column"]].to_numpy(),
    )
    print("2. identity swap")
    swap = identity_swap(model, cfg["templates"], cfg["swap_terms"], cfg["control_terms"], thresholds)
    print("3. label strictness")
    strict = label_strictness(df, groups, pred_col, {
        f"label: target >= {data_cfg['target_threshold']} (current)": float(data_cfg["target_threshold"]),
        "label: target >= 0.5 (standard Jigsaw)": 0.5,
        "only comments no rater called toxic (target = 0)": 0,
    })
    fp_targets = false_positive_targets(df, groups, error_col, [0, 0.2, 0.4, 0.6])
    print("4. identity count and length")
    count = identity_count_effect(df, identity_cols, pred_col)
    length, length_labels = length_effect(df, identity_cols, focus, pred_col, cfg["length_edges"] + [np.inf])

    result = {
        "threshold": t0,
        "focus_groups": focus,
        "identity_word_weights": weights,
        "identity_swap": swap,
        "label_strictness": strict,
        "false_positive_targets": fp_targets,
        "fpr_by_identity_count": count,
        "fpr_by_length": length,
    }
    # Manual review: the sample (with comment text) is regenerated each run and
    # stays out of git; the categories live in the text-free labels file.
    sample = review_sample(df, focus, error_col, int(cfg["review_per_group"]), int(cfg["seed"]))
    labels_path = Path(a.review_labels)
    if labels_path.exists():
        labels = pd.read_csv(labels_path, encoding="utf-8")
        sample = attach_labels(sample, labels)
        result["manual_review"] = review_summary(labels, cfg["review_harmless_categories"])
    sample_path = ROOT / "data" / "processed" / "fp_review_sample.csv"
    sample.to_csv(sample_path, index=False, encoding="utf-8")

    out_dir = Path(a.out_dir)
    (out_dir / "error_patterns.json").write_text(json.dumps(_clean(result), indent=2), encoding="utf-8")

    plots = Path(a.plots_dir)
    plots.mkdir(parents=True, exist_ok=True)
    plot_word_weights(weights, plots / "identity_word_weights.png")
    plot_identity_swap(swap, thresholds, plots / "identity_swap.png")
    plot_label_strictness(strict, groups, plots / "fpr_label_strictness.png")
    plot_count_and_length(count, length, length_labels, plots / "fpr_count_length.png")
    print(f"Wrote metrics/error_patterns.json, {sample_path.relative_to(ROOT)} and 4 plots")

    # ---- console summary
    print(f"\nIdentity words (train toxic rate overall {weights['train_base_rate']:.3f})")
    print(f"{'term':<14}{'coef':>8}{'pctile':>8}{'bare':>8}{'train n':>9}{'tox rate':>10}{'x base':>8}")
    for term, r in sorted(weights["terms"].items(), key=lambda kv: -kv[1]["bare_word_logit_shift"]):
        print(f"{term:<14}{r['word_coef']:>8.2f}{r['word_coef_percentile']:>8.1f}{r['bare_word_logit_shift']:>8.2f}"
              f"{r['train_comments']:>9}{r['train_toxic_rate']:>10.3f}{r['train_toxic_rate_ratio']:>8.2f}")
    print(f"\nIdentity swap: control mean prob {swap['control_mean_prob']:.3f}; "
          f"highest: \"{swap['example_highest']['sentence']}\" -> {swap['example_highest']['prob']:.3f}")
    flag_keys = [f"flagged_at_{t:.2f}" for t in thresholds]
    print(f"{'term':<14}{'mean p':>8}{'max p':>8}{'logit+':>8}" + "".join(f"{k[-4:]:>8}" for k in flag_keys))
    for term, r in sorted(swap["terms"].items(), key=lambda kv: -kv[1]["mean_prob"]):
        print(f"{term:<14}{r['mean_prob']:>8.3f}{r['max_prob']:>8.3f}{r['mean_logit_vs_control']:>8.2f}"
              + "".join(f"{r[k]:>8.2f}" for k in flag_keys))
    print("\nFPR gap under stricter 'non-toxic' definitions (* = significant, Holm)")
    rules = list(strict)
    print(f"{'group':<30}" + "".join(f"{'rule ' + str(i + 1):>14}" for i in range(len(rules))))
    for g in sorted(groups, key=lambda g: -strict[rules[0]]["groups"][g]["gap"]):
        cells = ""
        for rule in rules:
            r = strict[rule]["groups"][g]
            cells += f"{r['gap']:>+12.3f}{'*' if r['significant'] else ' ':>2}"
        print(f"{g:<30}{cells}")
    for i, rule in enumerate(rules):
        print(f"  rule {i + 1}: {rule} ({strict[rule]['n_negatives']:,} non-toxic comments)")
    print("\nShare of each group's false positives by human toxicity score")
    for g in focus:
        r = fp_targets[g]
        shares = "  ".join(f"{k}: {v:.2f}" for k, v in r["share_by_target"].items())
        print(f"{g:<30} n_fp={r['n_fp']:<5} target=0: {r['share_target_zero']:.2f}  {shares}")
    print("\nFPR by number of identities:", {k: round(v["fpr"], 3) for k, v in count.items()})
    print("FPR by length:")
    for name, rows in length.items():
        print(f"  {name:<14}", {k: round(v["fpr"], 3) for k, v in rows.items()})
    review = result.get("manual_review")
    if review:
        print(f"\nManual review of {review['n_reviewed']} false positives "
              f"(harmless: {review['share_harmless']:.0%})")
        for cat, share in review["share_by_category"].items():
            print(f"  {cat:<26}{share:>6.0%}")


if __name__ == "__main__":
    main()
