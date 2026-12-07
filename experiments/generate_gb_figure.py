import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "paper content" / "figures"
SCRATCH_DIR = Path(__file__).resolve().parent / "results"

sys.path.insert(0, str(SCRATCH_DIR))
import generate_paper_figures as gpf


def main():
    data = gpf.parse_tex_tables()
    gb = json.loads((SCRATCH_DIR / "new_gb_baselines.json").read_text(encoding="utf-8"))

    methods = [
        ("gothic", "GOTHIC (Ours)", "#2b7bba"),
        ("gbsc", "GBSC (IEEE TKDE 2023)", "#59a14f"),
        ("gb_dp", "GB-DP (IEEE TNNLS 2023)", "#f28e2b"),
        ("gbc", "GBC (Granular-Ball Hier.)", "#e15759"),
    ]

    means = {m[0]: {} for m in methods}
    for mkey, _, _ in methods:
        for met in ["nmi", "ari", "acc"]:
            if mkey == "gothic":
                vals = [data[(ds, "gothic")][met] for ds in gpf.DATASET_ORDER]
            else:
                vals = [gb[ds][mkey][met] for ds in gpf.DATASET_ORDER]
            means[mkey][met] = float(np.mean(vals))

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # Panel A
    ax = axes[0]
    x = np.arange(3)
    w = 0.18
    for idx, (mkey, label, col) in enumerate(methods):
        vals = [means[mkey]["nmi"], means[mkey]["ari"], means[mkey]["acc"]]
        bars = ax.bar(x + (idx - 1.5) * w, vals, w, label=label, color=col, edgecolor="black", linewidth=0.5)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Mean NMI", "Mean ARI", "Mean ACC"], fontsize=10)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("(a) Mean Performance vs. Granular-Ball Baselines (20 Datasets)", fontsize=10.3, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True)

    # Panel B: ACC on challenging benchmarks
    ax2 = axes[1]
    ds_sub = ["compound", "noisy_circles", "digits", "banknote", "ionosphere", "pendigits"]
    x2 = np.arange(len(ds_sub))
    for idx, (mkey, label, col) in enumerate(methods):
        if mkey == "gothic":
            vals = [data[(ds, "gothic")]["acc"] for ds in ds_sub]
        else:
            vals = [gb[ds][mkey]["acc"] for ds in ds_sub]
        bars = ax2.bar(x2 + (idx - 1.5) * w, vals, w, label=label, color=col, edgecolor="black", linewidth=0.5)
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds_sub, rotation=16, ha="right", fontsize=9.2)
    ax2.set_ylim(0, 1.22)
    ax2.set_ylabel("Test ACC", fontsize=10)
    ax2.set_title("(b) ACC on Non-Convex and High-Dimensional Benchmarks", fontsize=10.3, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "gb_comparison.png"
    fig.savefig(out, dpi=220, transparent=True)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
