import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "paper content" / "figures"
SCRATCH_DIR = Path(__file__).resolve().parent / "results"

import sys
sys.path.insert(0, str(SCRATCH_DIR))
import generate_paper_figures as gpf


def regenerate_fig4_clear_legend():
    data = gpf.parse_tex_tables()
    sup = json.loads(gpf.SUP_JSON.read_text(encoding="utf-8"))
    methods = [
        ("gothic", "GOTHIC (Ours)", "#2b7bba"),
        ("sup_pair_mlp", "Sup-PairMLP (No Transf.)", "#f28e2b"),
        ("seeded_kmeans", "Seeded-KMeans", "#59a14f"),
        ("nca_kmeans", "NCA+KMeans", "#e15759"),
        ("sup_mlp", "Sup-MLP (Classifier Upper Bound)", "#b07aa1"),
    ]
    means = {m[0]: {} for m in methods}
    for mkey, _, _ in methods:
        for met in ["nmi", "ari", "acc"]:
            if mkey == "gothic":
                vals = [data[(ds, "gothic")][met] for ds in gpf.DATASET_ORDER]
            else:
                vals = [sup[ds][mkey][met] for ds in gpf.DATASET_ORDER]
            means[mkey][met] = float(np.mean(vals))

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    ax = axes[0]
    x = np.arange(3)
    width = 0.15
    for idx, (mkey, label, color) in enumerate(methods):
        vals = [means[mkey]["nmi"], means[mkey]["ari"], means[mkey]["acc"]]
        bars = ax.bar(x + (idx - 2) * width, vals, width, label=label, color=color, edgecolor="black", linewidth=0.5)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Mean NMI", "Mean ARI", "Mean ACC"], fontsize=10)
    ax.set_ylim(0, 1.26)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("(a) Mean Performance vs. Supervised Baselines (20 Datasets)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.6, loc="upper center", ncol=2, frameon=True)

    ax2 = axes[1]
    ab_ds = ["breast_cancer", "vehicle", "pendigits", "olivetti_faces", "segment"]
    g_ari = [data[(d, "gothic")]["ari"] for d in ab_ds]
    p_ari = [sup[d]["sup_pair_mlp"]["ari"] for d in ab_ds]
    g_acc = [data[(d, "gothic")]["acc"] for d in ab_ds]
    p_acc = [sup[d]["sup_pair_mlp"]["acc"] for d in ab_ds]

    x2 = np.arange(len(ab_ds))
    w2 = 0.20
    b1 = ax2.bar(x2 - 1.5 * w2, g_ari, w2, label="GOTHIC ARI", color="#2b7bba", edgecolor="black", linewidth=0.5)
    b2 = ax2.bar(x2 - 0.5 * w2, p_ari, w2, label="No-Transf. ARI", color="#a6cee3", edgecolor="black", linewidth=0.5)
    b3 = ax2.bar(x2 + 0.5 * w2, g_acc, w2, label="GOTHIC ACC", color="#e6550d", edgecolor="black", linewidth=0.5)
    b4 = ax2.bar(x2 + 1.5 * w2, p_acc, w2, label="No-Transf. ACC", color="#fdae6b", edgecolor="black", linewidth=0.5)
    for bars in [b1, b2, b3, b4]:
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ab_ds, rotation=18, ha="right", fontsize=9.5)
    ax2.set_ylim(0, 1.20)
    ax2.set_ylabel("Score", fontsize=10)
    ax2.set_title("(b) Transformer Ablation on Complex Real Benchmarks", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, ncol=2, loc="upper center", frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "supervised_comparison.png"
    fig.savefig(out, dpi=220, transparent=True)
    plt.close(fig)
    print(f"Saved {out}")


def generate_robustness_runtime_fig():
    d1 = json.loads((SCRATCH_DIR / "diag_exp1_parallel.json").read_text())
    upg = json.loads((SCRATCH_DIR / "all_upgrade_summary.json").read_text())
    fixed = upg["fixed"]
    rt = upg["runtime"]

    # Panel A: 20-dataset mean ACC and ARI across protocol / connectivity variants
    labels = [
        "GOTHIC\n(Bal, Tuned)",
        "Fixed+kNN\n(Bal, 1-Rule)",
        "Fixed Naive\n(Bal, 1-Rule)",
        "Fixed+kNN\n(Rand 5-Seed)",
        "GOTHIC Tuned\n(Rand 5-Seed)",
        "k-means\n(Rand 5-Seed)",
    ]
    acc_vals = [
        float(np.mean([v["gothic"]["acc"]["mean"] for v in d1["balanced"].values()])),
        float(np.mean([v["bal_knn_acc"] for v in fixed.values()])),
        float(np.mean([v["bal_naive_acc"] for v in fixed.values()])),
        float(np.mean([v["rand5_acc"] for v in fixed.values()])),
        float(np.mean([v["gothic"]["acc"]["mean"] for v in d1["random"].values()])),
        float(np.mean([v["kmeans"]["acc"]["mean"] for v in d1["random"].values()])),
    ]
    ari_vals = [
        float(np.mean([v["gothic"]["ari"]["mean"] for v in d1["balanced"].values()])),
        float(np.mean([v["bal_knn_ari"] for v in fixed.values()])),
        float(np.mean([v["bal_naive_ari"] for v in fixed.values()])),
        float(np.mean([v["rand5_ari"] for v in fixed.values()])),
        float(np.mean([v["gothic"]["ari"]["mean"] for v in d1["random"].values()])),
        float(np.mean([v["kmeans"]["ari"]["mean"] for v in d1["random"].values()])),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.1))
    ax1 = axes[0]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, acc_vals, w, label="Mean ACC (20 Datasets)", color="#2b7bba", edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, ari_vals, w, label="Mean ARI (20 Datasets)", color="#e6550d", edgecolor="black", linewidth=0.5)
    for bars in (b1, b2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0, rotation=12, ha="right")
    ax1.set_ylim(0, 1.13)
    ax1.set_ylabel("Mean Score", fontsize=10)
    ax1.set_title("(a) Multi-Seed Split & Fixed-Rule Stabilization (20 Datasets)", fontsize=10.4, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel B: CPU Runtime scaling ordered by N
    ax2 = axes[1]
    ds_order = ["wine", "jain", "compound", "olivetti_faces", "breast_cancer", "digits", "segment", "pendigits"]
    ds_labels = [f"{d}\n(N={rt[d]['N']})" for d in ds_order]
    def parse_t(s):
        if str(s).startswith(">"):
            return 150.0
        return float(str(s).rstrip("s"))

    for key, lbl, col, mk in [
        ("gothic", "GOTHIC", "#2b7bba", "o"),
        ("idec", "IDEC", "#59a14f", "s"),
        ("hdbscan", "HDBSCAN", "#f28e2b", "^"),
        ("cgnn", "Contrastive GNN", "#9467bd", "D"),
        ("spectral", "Spectral Clustering", "#e15759", "X"),
    ]:
        ys = [parse_t(rt[d][key]) for d in ds_order]
        ax2.plot(np.arange(len(ds_order)), ys, marker=mk, color=col, linewidth=2.0, markersize=6, label=lbl)

    ax2.axhline(150.0, color="#c0392b", linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(0.05, 141.0, "150s timeout cap", color="#c0392b", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(np.arange(len(ds_order)))
    ax2.set_xticklabels(ds_labels, fontsize=7.8, rotation=15, ha="right")
    ax2.set_ylim(0, 175)
    ax2.set_ylabel("CPU Wall-Clock Time (seconds)", fontsize=10)
    ax2.set_title("(b) CPU Runtime Comparison Across Dataset Scales", fontsize=10.4, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.0, loc="upper left", ncol=2, frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "robustness_runtime.png"
    fig.savefig(out, dpi=220, transparent=True)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    regenerate_fig4_clear_legend()
    generate_robustness_runtime_fig()
