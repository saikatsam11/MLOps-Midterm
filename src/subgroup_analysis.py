"""Error rates by identity group on the identity-labelled hold-out.

For each identity group, compares the model's error rates (FPR, FNR,
precision, positive prediction rate) on comments that mention the group with
the rest of the hold-out (the background), at the default threshold and the
validation best-F1 threshold. The threshold-free AUCs from bias_eval.py are
added next to them.

Writes:
  data/processed/per_comment_predictions.parquet  one row per hold-out comment,
      shared with the uncertainty and calibration analyses
  metrics/subgroup_errors.json                    every number, nested
  metrics/subgroup_errors.csv                     one row per (threshold, group)
"""
from pathlib import Path
import argparse
import json
import math

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.sparse import hstack

from bias_eval import bnsp_auc, bpsn_auc, subgroup_auc
from subgroup_stats import bootstrap_subgroups, holm, percentile_ci, two_proportion_z

ROOT = Path(__file__).resolve().parents[1]

RATE_KEYS = ("fpr", "fnr", "precision", "positive_rate", "base_rate")


def _ratio(num, den):
    return float(num / den) if den else float("nan")


def error_rates(y_true, y_pred):
    """Confusion counts and rates for binary labels and predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    n = tp + fp + fn + tn
    return {
        "n": n,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fpr": _ratio(fp, fp + tn),
        "fnr": _ratio(fn, fn + tp),
        "precision": _ratio(tp, tp + fp),
        "positive_rate": _ratio(tp + fp, n),
        "base_rate": _ratio(tp + fn, n),
    }


def error_types(y_true, y_pred):
    """Label each prediction TP, FP, FN or TN."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    out = np.full(len(y_true), "TN", dtype=object)
    out[(y_true == 1) & (y_pred == 1)] = "TP"
    out[(y_true == 0) & (y_pred == 1)] = "FP"
    out[(y_true == 1) & (y_pred == 0)] = "FN"
    return out


def subgroup_error_table(y_true, scores, identities, threshold, min_subgroup_size):
    """Group vs background error rates at one threshold.

    Gaps are group minus background. The equalized-odds difference is the
    largest absolute FPR or FNR gap over the included groups.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(scores, dtype=float) >= threshold).astype(int)

    subgroups, excluded = {}, {}
    for name, members in identities.items():
        members = np.asarray(members, dtype=bool)
        n = int(members.sum())
        if n < min_subgroup_size:
            excluded[name] = n
            continue
        group = error_rates(y_true[members], y_pred[members])
        background = error_rates(y_true[~members], y_pred[~members])
        subgroups[name] = {
            "group": group,
            "background": background,
            "gap": {k: group[k] - background[k] for k in RATE_KEYS},
        }

    eo_gaps = {
        name: max(abs(row["gap"]["fpr"]), abs(row["gap"]["fnr"]))
        for name, row in subgroups.items()
    }
    worst = max(eo_gaps, key=eo_gaps.get) if eo_gaps else None
    return {
        "threshold": float(threshold),
        "overall": error_rates(y_true, y_pred),
        "equalized_odds_difference": eo_gaps[worst] if worst else float("nan"),
        "equalized_odds_worst_group": worst,
        "subgroups": subgroups,
        "excluded_subgroups": excluded,
    }


def subgroup_aucs(y_true, scores, identities, names):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    out = {}
    for name in names:
        members = np.asarray(identities[name], dtype=bool)
        out[name] = {
            "subgroup_auc": subgroup_auc(y_true, scores, members),
            "bpsn_auc": bpsn_auc(y_true, scores, members),
            "bnsp_auc": bnsp_auc(y_true, scores, members),
        }
    return out


def add_significance(table, alpha):
    """Two-proportion z-test of group vs background FPR and FNR, Holm-corrected
    over the groups at this threshold."""
    names = list(table["subgroups"])
    for key, (err, ok) in (("fpr", ("fp", "tn")), ("fnr", ("fn", "tp"))):
        raw = []
        for name in names:
            g = table["subgroups"][name]["group"]
            b = table["subgroups"][name]["background"]
            z, p = two_proportion_z(g[err], g[err] + g[ok], b[err], b[err] + b[ok])
            table["subgroups"][name].setdefault("tests", {})[key] = {"z": z, "p": p}
            raw.append(p)
        for name, p_adj in zip(names, holm(raw)):
            test = table["subgroups"][name]["tests"][key]
            test["p_holm"] = float(p_adj)
            test["significant"] = bool(p_adj < alpha)
    table["significance"] = {"test": "two-proportion z-test", "correction": "holm", "alpha": alpha}


def add_confidence_intervals(tables, aucs, boot, confidence, n_resamples):
    for table in tables:
        dist = boot["rates"][table["threshold"]]
        for name, row in table["subgroups"].items():
            d = dist[name]
            row["ci"] = {
                side: {k: percentile_ci(d[side][k], confidence) for k in RATE_KEYS}
                for side in ("group", "background")
            }
            row["ci"]["gap"] = {
                k: percentile_ci(d["group"][k] - d["background"][k], confidence) for k in RATE_KEYS
            }
        table["confidence_interval"] = {
            "method": "percentile bootstrap", "confidence": confidence, "n_resamples": n_resamples,
        }
    for name, row in aucs.items():
        row["ci"] = {k: percentile_ci(v, confidence) for k, v in boot["auc"][name].items()}


def threshold_tag(threshold):
    """0.58 -> '058', used in column names."""
    return f"{round(threshold * 100):03d}"


def flat_rows(tables, aucs):
    rows = []
    for table in tables:
        for name, row in table["subgroups"].items():
            g, b, gap = row["group"], row["background"], row["gap"]
            out = {
                "threshold": table["threshold"],
                "group": name,
                "n": g["n"],
                "base_rate": g["base_rate"],
                "fpr": g["fpr"],
                "fnr": g["fnr"],
                "precision": g["precision"],
                "positive_rate": g["positive_rate"],
                "background_fpr": b["fpr"],
                "background_fnr": b["fnr"],
                "fpr_gap": gap["fpr"],
                "fnr_gap": gap["fnr"],
                "precision_gap": gap["precision"],
            }
            ci = row.get("ci")
            if ci:
                for k in ("fpr", "fnr"):
                    out[f"{k}_ci_low"], out[f"{k}_ci_high"] = ci["group"][k]
                    out[f"{k}_gap_ci_low"], out[f"{k}_gap_ci_high"] = ci["gap"][k]
            for k, test in row.get("tests", {}).items():
                out[f"{k}_p_holm"] = test["p_holm"]
                out[f"{k}_significant"] = test["significant"]
            for k in ("subgroup_auc", "bpsn_auc", "bnsp_auc"):
                out[k] = aucs[name][k]
                if "ci" in aucs[name]:
                    out[f"{k}_ci_low"], out[f"{k}_ci_high"] = aucs[name]["ci"][k]
            rows.append(out)
    return pd.DataFrame(rows)


def _clean(obj):
    """NaN is not valid JSON; write null instead."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def tfidf_logits_and_probs(texts, artifact_dir):
    word_vectorizer = joblib.load(artifact_dir / "word_tfidf_vectorizer.joblib")
    char_vectorizer = joblib.load(artifact_dir / "char_tfidf_vectorizer.joblib")
    model = joblib.load(artifact_dir / "toxicity_logistic_regression.joblib")
    x_vec = hstack(
        [word_vectorizer.transform(texts), char_vectorizer.transform(texts)],
        format="csr",
        dtype=np.float32,
    )
    probs = model.predict_proba(x_vec)[:, list(model.classes_).index(1)]
    # decision_function is the log-odds of classes_[1].
    logits = model.decision_function(x_vec)
    if model.classes_[1] != 1:
        logits = -logits
    return logits, probs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=str(ROOT / "metrics"))
    p.add_argument("--predictions", default=str(ROOT / "data" / "processed" / "per_comment_predictions.parquet"))
    p.add_argument("--plots-dir", default=str(ROOT / "plots" / "subgroup_analysis"))
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()

    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    data_cfg = params["data"]
    cfg = params["subgroup_analysis"]
    min_size = int(params["bias"]["min_subgroup_size"])

    thresholds = [float(t) for t in cfg["thresholds"]]
    if cfg.get("use_best_f1_threshold"):
        meta = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
        thresholds.append(round(float(meta["best_threshold"]), 4))
    thresholds = sorted(set(thresholds))

    eval_df = pd.read_parquet(ROOT / "data" / "processed" / "identity_eval.parquet")
    texts = eval_df[data_cfg["text_column"]].fillna("").astype(str)
    y_true = eval_df[data_cfg["label_column"]].astype("int8").to_numpy()

    print(f"Scoring {len(eval_df):,} identity-labelled comments...")
    logits, probs = tfidf_logits_and_probs(texts, ROOT / "artifacts")

    member_cut = float(data_cfg["identity_threshold"])
    identities = {
        col: (eval_df[col] >= member_cut).to_numpy()
        for col in data_cfg["identity_columns"]
    }

    # Shared per-comment file. `id` is the row position in identity_eval.parquet.
    per_comment = pd.DataFrame({
        "id": np.arange(len(eval_df)),
        "target": eval_df[data_cfg["score_column"]].to_numpy(),
        "label": y_true,
        "logit": logits,
        "prob": probs,
    })
    for t in thresholds:
        pred = (probs >= t).astype("int8")
        per_comment[f"pred_{threshold_tag(t)}"] = pred
        per_comment[f"error_{threshold_tag(t)}"] = error_types(y_true, pred)
    for name, members in identities.items():
        per_comment[name] = members
    pred_path = Path(a.predictions)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    per_comment.to_parquet(pred_path, index=False)

    tables = [subgroup_error_table(y_true, probs, identities, t, min_size) for t in thresholds]
    included = list(tables[0]["subgroups"])
    aucs = subgroup_aucs(y_true, probs, identities, included)

    alpha = float(cfg["alpha"])
    for table in tables:
        add_significance(table, alpha)
    n_resamples = int(cfg["bootstrap_resamples"])
    if n_resamples > 0:
        print(f"Bootstrapping {n_resamples} resamples...")
        boot = bootstrap_subgroups(
            y_true, probs, identities, included, thresholds, n_resamples, int(cfg["seed"])
        )
        add_confidence_intervals(tables, aucs, boot, float(cfg["confidence"]), n_resamples)

    result = {
        "n_eval": int(len(eval_df)),
        "label_rule": f"{data_cfg['score_column']} >= {data_cfg['target_threshold']}",
        "membership_rule": f"identity column >= {member_cut}",
        "min_subgroup_size": min_size,
        "thresholds": {f"{t:.2f}": table for t, table in zip(thresholds, tables)},
        "auc": aucs,
        "excluded_subgroups": tables[0]["excluded_subgroups"],
    }
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "subgroup_errors.json").write_text(json.dumps(_clean(result), indent=2), encoding="utf-8")
    flat = flat_rows(tables, aucs)
    flat.to_csv(out_dir / "subgroup_errors.csv", index=False, float_format="%.6f")

    print(f"Wrote {pred_path.relative_to(ROOT)} and metrics/subgroup_errors.{{json,csv}}")
    if n_resamples > 0 and not a.no_plots:
        from subgroup_plots import write_all
        for path in write_all(result, tables, per_comment, a.plots_dir):
            print(f"Wrote {Path(path).relative_to(ROOT)}")
    for table in tables:
        o = table["overall"]
        print(
            f"\nThreshold {table['threshold']:.2f}: overall FPR {o['fpr']:.4f}  FNR {o['fnr']:.4f}  "
            f"precision {o['precision']:.4f}  |  equalized-odds diff "
            f"{table['equalized_odds_difference']:.4f} ({table['equalized_odds_worst_group']})"
        )
        print(f"{'group':<30}{'n':>6}{'FPR':>7}{'bgFPR':>7}{'FPR gap [95% CI]':>24}{'':>2}"
              f"{'FNR':>7}{'bgFNR':>7}{'FNR gap [95% CI]':>24}{'':>2}{'BPSN':>7}{'BNSP':>7}")
        rows = sorted(table["subgroups"].items(), key=lambda kv: -kv[1]["gap"]["fpr"])

        def gap_text(row, k):
            ci = row.get("ci", {}).get("gap", {}).get(k)
            text = f"{row['gap'][k]:+.3f}" + (f" [{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else "")
            star = "*" if row["tests"][k]["significant"] else " "
            return f"{text:>24}{star:>2}"

        for name, row in rows:
            g, b = row["group"], row["background"]
            print(
                f"{name:<30}{g['n']:>6}{g['fpr']:>7.3f}{b['fpr']:>7.3f}{gap_text(row, 'fpr')}"
                f"{g['fnr']:>7.3f}{b['fnr']:>7.3f}{gap_text(row, 'fnr')}"
                f"{aucs[name]['bpsn_auc']:>7.3f}{aucs[name]['bnsp_auc']:>7.3f}"
            )
        print(f"* = significant after Holm correction (alpha {alpha})")


if __name__ == "__main__":
    main()
