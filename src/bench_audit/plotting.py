from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGES = [
    "Stage 1: Exact N-gram",
    "Stage 2: MinHash-LSH",
    "Stage 3: Dense Embeddings",
]


def plot_threshold_sweep(sweep, thresholds, asset_dir="assets"):
    out = Path(asset_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=300)
    for ax, metric in zip(axes, ["Precision", "Recall", "F1"]):
        for stage in STAGES:
            rows = sweep[(sweep["Stage"] == stage)].sort_values("Threshold")
            ax.plot(rows["Threshold"], rows[metric], marker="o", ms=2, label=stage)
            ax.axvline(thresholds[stage], linestyle="--", alpha=0.7)
        ax.set_title(metric)
        ax.set_xlabel("Threshold")
        ax.set_ylabel(metric)
        ax.set_xlim(0.05, 0.95)
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out/"threshold_sweep_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lsh_scaling(lsh_benchmark, asset_dir="assets"):
    out = Path(asset_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(lsh_benchmark)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.plot(rows["corpus_size"], rows["lsh_mean_ms"], marker="o", label="Sliding MinHash-LSH")
    ax.plot(rows["corpus_size"], rows["brute_mean_ms"], marker="o", label="Brute-force Jaccard")
    ax.set_xlabel("Corpus documents")
    ax.set_ylabel("Mean lookup latency (ms/query)")
    ax.set_title("LSH vs. Brute-Force Lookup Scaling")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"lsh_latency_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_leak_heatmap(test_evaluation, asset_dir="assets"):
    out = Path(asset_dir)
    out.mkdir(parents=True, exist_ok=True)
    categories = ["exact", "buried", "noisy", "paraphrased", "clean"]
    names = list(test_evaluation.keys())
    values = np.asarray([
        [test_evaluation[name]["leak_type_recall"][category] for category in categories]
        for name in names
    ])
    fig, ax = plt.subplots(figsize=(11, max(5, len(names)*0.7)), dpi=300)
    im = ax.imshow(values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(categories)), labels=categories)
    ax.set_yticks(np.arange(len(names)), labels=names)
    ax.set_xlabel("Leak type (clean = FPR)")
    ax.set_ylabel("Pipeline")
    for i in range(len(names)):
        for j in range(len(categories)):
            ax.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")
    fig.colorbar(im, ax=ax, label="Recall / false-positive rate")
    fig.tight_layout()
    fig.savefig(out/"leak_type_recall_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
