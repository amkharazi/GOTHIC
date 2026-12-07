import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "paper content" / "figures"
TEX_PATH = REPO_ROOT / "paper content" / "sn-article-template" / "sn-article.tex"
SUP_JSON = Path(__file__).resolve().parent / "results" / "supervised_baselines.json"

DATASET_ORDER = [
    "compound", "aggregation", "d31", "flame",
    "jain", "noisy_circles", "pathbased", "r15", "noisy_moons",
    "wine", "iris", "breast_cancer", "digits", "olivetti_faces",
    "seeds", "banknote", "ionosphere", "vehicle", "segment", "pendigits",
]

METHOD_ORDER = [
    ("gothic", "GOTHIC"),
    ("kmeans", "k-means"),
    ("spectral", "Spectral"),
    ("dbscan", "DBSCAN"),
    ("amd_dbscan", "AMD-DBSCAN"),
    ("mdbscan", "mDBSCAN"),
    ("hdbscan", "HDBSCAN"),
    ("insdpc", "INSDPC"),
    ("idec", "IDEC"),
    ("gnn", "GNN"),
    ("gnn_contrastive", "GNN-Contr."),
]


def parse_tex_tables():
    """Parse exact values from Tables 5, 6, 7, 8 in sn-article.tex so heatmaps match tables 100%."""
    tex = TEX_PATH.read_text(encoding="utf-8")
    data = {}  # (ds, model) -> dict(nmi, fmi, ari, ami, acc)

    for lbl in ["tab:metrics_synth_a", "tab:metrics_synth_b", "tab:metrics_real", "tab:metrics_real_b"]:
        m = re.search(r"\\begin\{table\}(?:(?!\\begin\{table\}).)*?\\label\{" + re.escape(lbl) + r"\}.*?\\end\{table\}", tex, re.S)
        assert m, f"Missing {lbl}"
        block = m.group(0)
        sub_blocks = block.split("\\midrule")
        for sb in sub_blocks[1:]:
            if "\\bottomrule" in sb:
                sb = sb.split("\\bottomrule")[0]
            rows = []
            ds_name = None
            for raw_line in sb.splitlines():
                line = raw_line.strip()
                if "&" not in line or "Dataset & Model" in line or line.startswith("%"):
                    continue
                parts = [p.strip() for p in line.rstrip("\\").split("&")]
                if len(parts) != 7:
                    continue
                ds_col = parts[0].replace("\\_", "_").strip()
                mdl_col = parts[1].replace("\\_", "_").strip()
                if ds_col:
                    ds_name = ds_col
                rows.append((mdl_col, parts[2:]))
            if ds_name is None:
                continue
            for mdl_col, val_strs in rows:
                vals = []
                valid = True
                for v in val_strs:
                    v_clean = re.sub(r"\\textbf\{([^}]*)\}", r"\1", v).strip()
                    if v_clean in ("--", "-", ""):
                        valid = False
                        break
                    vals.append(float(v_clean))
                data[(ds_name, mdl_col)] = (
                    dict(nmi=vals[0], fmi=vals[1], ari=vals[2], ami=vals[3], acc=vals[4]) if valid else None
                )
    return data


def plot_acc_heatmap(data):
    mat = np.full((len(DATASET_ORDER), len(METHOD_ORDER)), np.nan)
    for i, ds in enumerate(DATASET_ORDER):
        for j, (mkey, _) in enumerate(METHOD_ORDER):
            entry = data.get((ds, mkey))
            if entry is not None:
                mat[i, j] = entry["acc"]

    fig, ax = plt.subplots(figsize=(14, 9.5))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#d9d9d9")
    im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(METHOD_ORDER)))
    ax.set_xticklabels([lbl for _, lbl in METHOD_ORDER], rotation=30, ha="right", fontsize=10)
    ax.set_yticks(np.arange(len(DATASET_ORDER)))
    ax.set_yticklabels(DATASET_ORDER, fontsize=10)

    for i in range(len(DATASET_ORDER)):
        for j in range(len(METHOD_ORDER)):
            val = mat[i, j]
            if np.isnan(val):
                ax.text(j, i, "N/A", ha="center", va="center", color="#333333", fontsize=8.5, fontweight="bold")
            else:
                txt_color = "black" if val >= 0.55 else "white"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5)

    # Subtle separator between synthetic (9) and real (11)
    ax.axhline(8.5, color="white", linewidth=2.0, linestyle="--")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("ACC", fontsize=10)
    ax.set_title("Clustering Accuracy (ACC) Across All 20 Datasets and 11 Methods", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Methods", fontsize=10)
    ax.set_ylabel("Datasets (Synthetic top 9 | Real bottom 11)", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "gothic_acc_heatmap.png"
    fig.savefig(out, dpi=200, transparent=True)
    plt.close(fig)
    print(f"Saved {out}")


def plot_mean_metrics_heatmap(data):
    metrics = ["nmi", "fmi", "ari", "ami", "acc"]
    metric_labels = ["NMI", "FMI", "ARI", "AMI", "ACC"]
    mat = np.zeros((len(METHOD_ORDER), len(metrics)))

    for i, (mkey, _) in enumerate(METHOD_ORDER):
        for j, met in enumerate(metrics):
            vals = [data[(ds, mkey)][met] for ds in DATASET_ORDER if data.get((ds, mkey)) is not None]
            mat[i, j] = float(np.mean(vals))

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_yticks(np.arange(len(METHOD_ORDER)))
    ax.set_yticklabels([lbl for _, lbl in METHOD_ORDER], fontsize=10)

    for i in range(len(METHOD_ORDER)):
        for j in range(len(metrics)):
            val = mat[i, j]
            txt_color = "black" if val >= 0.55 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold" if i == 0 else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    ax.set_title("Mean External Metrics Averaged Across All 20 Datasets*", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Metrics (*Spectral averaged over 19 completed datasets)", fontsize=9.5)
    ax.set_ylabel("Methods", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "gothic_mean_metrics_heatmap.png"
    fig.savefig(out, dpi=200, transparent=True)
    plt.close(fig)
    print(f"Saved {out}")


def plot_supervised_comparison(data):
    sup = json.loads(SUP_JSON.read_text(encoding="utf-8"))
    methods = [
        ("gothic", "GOTHIC (Ours)", "#2b7bba"),
        ("sup_pair_mlp", "Sup-PairMLP (No Transf.)", "#f28e2b"),
        ("seeded_kmeans", "Seeded-KMeans", "#59a14f"),
        ("nca_kmeans", "NCA+KMeans", "#e15759"),
        ("sup_mlp", "Sup-MLP (Point-wise)", "#b07aa1"),
    ]

    # Compute mean NMI, ARI, ACC across all 20 datasets
    means = {m[0]: {} for m in methods}
    for mkey, _, _ in methods:
        for met in ["nmi", "ari", "acc"]:
            if mkey == "gothic":
                vals = [data[(ds, "gothic")][met] for ds in DATASET_ORDER]
            else:
                vals = [sup[ds][mkey][met] for ds in DATASET_ORDER]
            means[mkey][met] = float(np.mean(vals))

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Panel A: 20-dataset average NMI / ARI / ACC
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
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("(a) Mean Performance vs. Supervised Baselines (20 Datasets)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper center", ncol=3, frameon=True)

    # Panel B: Transformer Self-Attention Ablation (GOTHIC vs Sup-PairMLP) on challenging real benchmarks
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
    fig.savefig(out, dpi=200, transparent=True)
    plt.close(fig)
    print(f"Saved {out}")


def plot_label_budget_curves():
    fracs = [10, 25, 50, 100]
    curves = {
        "noisy_moons": {"nmi": [1.00, 1.00, 1.00, 1.00], "ari": [1.00, 1.00, 1.00, 1.00]},
        "banknote":    {"nmi": [0.8088, 0.8088, 0.8088, 0.8088], "ari": [0.8588, 0.8588, 0.8588, 0.8588]},
        "digits":      {"nmi": [0.9517, 0.9945, 0.9945, 0.9945], "ari": [0.8661, 0.9938, 0.9938, 0.9938]},
        "pendigits":   {"nmi": [0.9162, 0.9356, 0.9369, 0.9352], "ari": [0.7788, 0.8423, 0.8492, 0.8402]},
        "compound":    {"nmi": [0.2089, 0.6882, 0.9445, 1.0000], "ari": [0.0096, 0.4770, 0.9251, 1.0000]},
        "jain":        {"nmi": [0.0000, 0.0000, 0.0000, 1.0000], "ari": [0.0000, 0.0000, 0.0000, 1.0000]},
    }
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    markers = ["o", "s", "^", "D", "v", "P"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for (ds, d), col, mk in zip(curves.items(), colors, markers):
        axes[0].plot(fracs, d["nmi"], marker=mk, color=col, linewidth=2.0, markersize=6, label=ds)
        axes[1].plot(fracs, d["ari"], marker=mk, color=col, linewidth=2.0, markersize=6, label=ds)

    for ax, title, yl in [
        (axes[0], "(a) Test NMI vs. Training Label Budget", "Test NMI"),
        (axes[1], "(b) Test ARI vs. Training Label Budget", "Test ARI"),
    ]:
        ax.set_xticks(fracs)
        ax.set_xticklabels([f"{f}%" for f in fracs])
        ax.set_ylim(-0.05, 1.06)
        ax.set_xlabel("Labeled Training Samples (%)", fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    out = FIG_DIR / "label_budget_curves.png"
    fig.savefig(out, dpi=200, transparent=True)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    data = parse_tex_tables()
    plot_acc_heatmap(data)
    plot_mean_metrics_heatmap(data)
    plot_supervised_comparison(data)
    plot_label_budget_curves()


if __name__ == "__main__":
    main()
