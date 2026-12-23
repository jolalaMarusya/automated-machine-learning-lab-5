import numpy as np

from src.config import PSI_BINS, PSI_THRESHOLD

MONITORED = ("age",)


def psi(reference, current, bins=PSI_BINS):
    reference, current = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    if not reference.size or not current.size or not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError("PSI requires two non-empty samples of finite values")
    inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.r_[-np.inf, inner, np.inf]
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    # Pseudocounts make empty bins safe and both smoothed distributions sum to one.
    ref_rates = (ref_counts + 0.5) / (len(reference) + 0.5 * len(ref_counts))
    cur_rates = (cur_counts + 0.5) / (len(current) + 0.5 * len(cur_counts))
    return {
        "psi": float(np.sum((cur_rates - ref_rates) * np.log(cur_rates / ref_rates))),
        "inner_edges": inner.tolist(), "reference_counts": ref_counts.tolist(),
        "current_counts": cur_counts.tolist(),
        "reference_mean": float(reference.mean()), "current_mean": float(current.mean()),
    }


def compare(reference, current):
    features = {field: psi(reference[field], current[field]) for field in MONITORED}
    triggered = [field for field, info in features.items() if info["psi"] > PSI_THRESHOLD]
    return {"threshold": PSI_THRESHOLD, "features": features, "triggered": triggered, "drift": bool(triggered)}


def plot_drift(report, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(MONITORED), figsize=(8.5 * len(MONITORED), 4.3), squeeze=False)
    for field, ax in zip(MONITORED, axes[0]):
        info = report["features"][field]
        edges = [f"{edge:g}" for edge in info["inner_edges"]]
        labels = [f"<{edges[0]}"] if edges else ["All ages"]
        labels += [f"{left}–<{right}" for left, right in zip(edges, edges[1:])]
        if edges:
            labels.append(f"≥{edges[-1]}")
        x = np.arange(len(labels))
        for counts, offset, label, color in (
            (info["reference_counts"], -0.19, "Reference", "#285780"),
            (info["current_counts"], 0.19, "Current", "#b25238"),
        ):
            ax.bar(x + offset, np.array(counts) / sum(counts) * 100, width=0.36, label=label, color=color)
        ax.set(xticks=x, xticklabels=labels, xlabel="Age, years", ylabel="Share of sample, %",
               title=f"Age distribution: {report['scenario']} | PSI {info['psi']:.3f}")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=155)
    plt.close(fig)
