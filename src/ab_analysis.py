import argparse
import json
from math import hypot, sqrt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, norm, ttest_ind
from sklearn.metrics import roc_curve

from src.ab_store import ABStore, assign_group, experiment_id, holdout_identity
from src.config import REPORTS_DIR
from src.io_utils import sha256, write_bytes, write_json
from src.metrics import scores
from src.prepare_data import dataframe_bytes, read_split
from src.schema import FEATURES, ROW_ID, TARGET

COLORS = ("#285780", "#b25238")
GROUPS = ("A", "B")


def wilson(successes, n, alpha):
    if not n:
        return None
    z = norm.ppf(1 - alpha / 2)
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n**2)) / (1 + z * z / n)
    return [float(max(0, center - half)), float(min(1, center + half))]


def group_metrics(rows, alpha):
    n = len(rows)
    if not n:
        return dict.fromkeys((
            "accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix",
            "approval_rate", "correct_rate", "false_approval_rate_bad", "bad_recall",
            "bad_share_of_approvals", "accuracy_ci", "bad_recall_ci", "latency_mean_ms", "latency_p95_ms",
        )) | {"requests": 0}
    result = scores([row["true_label"] for row in rows], [row["predicted"] for row in rows],
                    [row["probability_good"] for row in rows])
    (tn, fp), (fn, tp) = result["confusion_matrix"]
    latency = [row["latency_ms"] for row in rows]
    return {
        **result, "requests": n,
        "approval_rate": (tp + fp) / n, "correct_rate": result["accuracy"],
        "false_approval_rate_bad": fp / (tn + fp) if tn + fp else None,
        "bad_recall": tn / (tn + fp) if tn + fp else None,
        "bad_share_of_approvals": fp / (tp + fp) if tp + fp else None,
        "accuracy_ci": wilson(tp + tn, n, alpha), "bad_recall_ci": wilson(tn, tn + fp, alpha),
        "latency_mean_ms": float(np.mean(latency)), "latency_p95_ms": float(np.quantile(latency, .95)),
    }


def accuracy_test(a, b):
    result = {"method": None, "p_value": None, "difference_b_minus_a": None,
              "difference_ci": None, "observed_counts": None, "expected_counts": None}
    if not a["requests"] or not b["requests"]:
        return result

    table = []
    for group in (a, b):
        (tn, fp), (fn, tp) = group["confusion_matrix"]
        table.append([tn + tp, fp + fn])
    counts = np.asarray(table)
    expected = np.outer(counts.sum(axis=1), counts.sum(axis=0)) / counts.sum()
    if expected.min() >= 5:
        method, p_value = "chi_square", chi2_contingency(counts, correction=False).pvalue
    else:
        method, p_value = "fisher_exact", fisher_exact(counts, alternative="two-sided").pvalue
    delta = b["accuracy"] - a["accuracy"]
    a_lower, a_upper = a["accuracy_ci"]
    b_lower, b_upper = b["accuracy_ci"]
    interval = [delta - hypot(b["accuracy"] - b_lower, a_upper - a["accuracy"]),
                delta + hypot(b_upper - b["accuracy"], a["accuracy"] - a_lower)]
    return {
        "method": method, "p_value": float(p_value), "difference_b_minus_a": delta,
        "difference_ci": interval, "observed_counts": table, "expected_counts": expected.tolist(),
    }


def checked_observations(store, experiment):
    name = experiment["experiment_id"]
    rows, errors = store.observations(name)
    holdout = read_split("ab_test")
    if sha256(dataframe_bytes(holdout)) != experiment["data_sha256"]:
        raise ValueError("Holdout differs from the frozen experiment")
    expected = {}
    for item in holdout.to_dict(orient="records"):
        user, key = holdout_identity(name, item[ROW_ID])
        expected[key] = (user, item[TARGET], {field: item[field] for field in FEATURES})
    grouped = {group: [] for group in GROUPS}
    for row in rows:
        try:
            user, label, features = expected[row["request_id"]]
        except KeyError as error:
            raise ValueError("Unexpected request in the holdout experiment") from error
        group = assign_group(user, experiment["b_percent"])
        if (row["user_id"] != user or row["ab_group"] != group or row["model_version"] != experiment[f"version_{group.lower()}"]
                or json.loads(row["features"]) != features or row["true_label"] not in (label, None)):
            raise ValueError(f"Holdout prediction does not match the experiment: {row['request_id']}")
        if row["true_label"] is not None:
            grouped[group].append(row)
    if experiment["state"] == "complete" and sum(map(len, grouped.values())) != len(holdout):
        raise ValueError("Completed experiment requires the entire labelled holdout")
    return grouped, errors


def collect_report(name, store=None):
    experiment_id(name)
    store = store if store is not None else ABStore()
    experiment = store.experiment(name)
    if experiment is None:
        raise ValueError(f"Unknown experiment: {name}")
    grouped, errors = checked_observations(store, experiment)
    policy = json.loads(experiment["policy_json"])
    alpha = policy["alpha"]
    summary = {group: group_metrics(grouped[group], alpha) for group in GROUPS}
    a, b = [summary[group] for group in GROUPS]
    times = [[row["latency_ms"] for row in grouped[group]] for group in GROUPS]
    latency_p = None
    if min(map(len, times)) >= 2 and any(np.std(values) > 0 for values in times):
        p = ttest_ind(*times, equal_var=False).pvalue
        if np.isfinite(p):
            latency_p = float(p)
    result = {
        **{key: value for key, value in experiment.items() if key != "policy_json"},
        "policy": policy, "groups": summary, "technical_errors": errors,
        "accuracy_test": accuracy_test(a, b),
        "latency_test": {"method": "welch_t" if latency_p is not None else None, "p_value": latency_p},
    }
    return result, grouped


def draw_reports(report, grouped, directory):
    groups = report["groups"]
    fig, (metrics_ax, roc_ax) = plt.subplots(1, 2, figsize=(11, 4))
    names = ("accuracy", "precision", "recall", "f1", "roc_auc")
    indexes = np.arange(len(names))
    for group, color, offset in zip(GROUPS, COLORS, (-0.19, 0.19)):
        label = f"{group} (v{report[f'version_{group.lower()}']})"
        values = np.asarray([groups[group][name] for name in names], dtype=float)
        metrics_ax.bar(indexes + offset, values, width=.36, label=label, color=color)
        if groups[group]["roc_auc"] is not None:
            fpr, tpr, _ = roc_curve([row["true_label"] for row in grouped[group]],
                                    [row["probability_good"] for row in grouped[group]])
            roc_ax.plot(fpr, tpr, color=color, label=f"{label}, AUC {groups[group]['roc_auc']:.3f}")
    metrics_ax.set(title="Classification metrics", ylim=(0, 1.08), xticks=indexes,
                   xticklabels=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    metrics_ax.legend(frameon=False, loc="upper left")
    roc_ax.plot([0, 1], [0, 1], "--", color="#91a2ae", label="Chance")
    roc_ax.set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    roc_ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(directory / "ab_metrics_roc.png", dpi=155)
    plt.close(fig)

    scale = max((max(map(max, group["confusion_matrix"])) for group in groups.values()
                 if group["confusion_matrix"]), default=1)
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.9))
    for group, ax in zip(GROUPS, axes):
        matrix = groups[group]["confusion_matrix"]
        ax.set(title=f"Group {group}", xlabel="Predicted", ylabel="True", xticks=[0, 1],
               yticks=[0, 1], xticklabels=["bad", "good"], yticklabels=["bad", "good"])
        if matrix is None:
            ax.text(.5, .5, "No observations", transform=ax.transAxes, ha="center")
            continue
        ax.imshow(matrix, vmin=0, vmax=scale, cmap="Blues")
        for y, row in enumerate(matrix):
            for x, value in enumerate(row):
                ax.text(x, y, value, ha="center", va="center", color="white" if value > scale * .55 else "black")
    fig.tight_layout()
    fig.savefig(directory / "ab_confusion.png", dpi=155)
    plt.close(fig)

    fig, (traffic, latency) = plt.subplots(1, 2, figsize=(8.6, 3.7))
    traffic.bar(GROUPS, [groups[group]["requests"] for group in GROUPS], color=COLORS)
    traffic.set(title="Observed traffic", ylabel="Requests", xlabel="Group")
    latency.bar(GROUPS, [groups[group]["latency_mean_ms"] or 0 for group in GROUPS], color=COLORS)
    latency.set(title="Mean inference time", ylabel="Milliseconds", xlabel="Group")
    for ax in (traffic, latency):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(directory / "ab_traffic_latency.png", dpi=155)
    plt.close(fig)


def analyze(name, store=None):
    report, grouped = collect_report(name, store)
    directory = REPORTS_DIR / "ab" / name
    write_json(directory / "ab_metrics.json", report)
    table = pd.DataFrame.from_dict(report["groups"], orient="index")
    table.insert(0, "model_version", [report["version_a"], report["version_b"]])
    write_bytes(directory / "ab_metrics.csv", table.to_csv(index_label="group").encode())
    draw_reports(report, grouped, directory)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_id")
    args = parser.parse_args()
    print(json.dumps(analyze(args.experiment_id), ensure_ascii=False, indent=2))
