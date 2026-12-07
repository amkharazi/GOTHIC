# GOTHIC: Graph-Overclustered Transformer-based Hierarchical Integrated Clustering

**Authors:** Amir Mohammad Kharazi, Hossein Eyvazi, Maedeh Sadat Tahaei  
**Affiliation:** SIML Lab, Artificial Intelligence Group, Department of Computer Engineering, Iran University of Science and Technology (IUST), Tehran, Iran  
**Repository:** [https://github.com/amkharazi/GOTHIC](https://github.com/amkharazi/GOTHIC)

---

## Overview

**GOTHIC** frames clustering as **micro-cluster merging**:

1. **Over-clustering (`K`-means):** Partition training data into $K$ compact micro-clusters and extract geometric descriptors (centroid, log-size, mean radius, radius std, log-density) plus top-$b$ outer-shell boundary representatives.
2. **Sparse micro-cluster graph:** Connect micro-clusters via a data-adaptive distance quantile threshold `--dist_quantile` (optionally reinforced by a symmetric `--min_knn` connectivity floor) with 5D edge features combining centroid proximity, boundary-shell distance, and log-density compatibility.
3. **Transformer pair scorer:** Encode unordered micro-cluster tokens with multi-head global self-attention and predict pairwise merge probabilities $p_{ij}$ using a pair MLP trained on same-cluster micro-cluster targets.
4. **Greedy hierarchical merging (Union-Find):** Merge highest-probability pairs (optionally prioritized via two-stage confidence floor `--prob_floor`) until $K_{\mathrm{target}}$ macro-clusters remain, with a deterministic centroid-distance fallback. At test time, inference is completely **label-free** via nearest-micro-centroid assignment.

---

## What's New in This Release

- **Expanded 20-Benchmark Suite (`dataset.py`, `loader.py`):** Added `noisy_moons` (`make_moons`) and 6 OpenML benchmarks (`seeds`, `banknote`, `segment`, `ionosphere`, `vehicle`, `pendigits`, $N=10{,}992$) alongside the original 13 SIPU/UCI/sklearn benchmarks (`9` synthetic + `11` real).
- **Graph Stabilization & Two-Stage Merging (`gothic_model.py`):**
  - `--min_knn <int>`: Minimum symmetric $k$-NN degree floor per micro-node (eliminates isolated boundary collapses under a single fixed rule).
  - `--prob_floor <float>`: Confidence-first stage-1 Union-Find threshold before fallback merges.
- **Comprehensive Evaluation Suite (`experiments/`):**
  - **Granular-Ball Baselines:** `GBSC` (TKDE 2023), `GB-DP` (TNNLS 2023), `GBC`.
  - **Supervised & Architectural Ablations:** `Seeded-KMeans`, `NCA+KMeans`, `Sup-MLP`, `Sup-PairMLP` (no-Transformer ablation).
  - **Multi-Seed Split Robustness & Single-Rule Fixed Config:** 5-seed random 80%/20% splits, 3-seed balanced splits, `Fixed Naive` vs. `Fixed+kNN`.
  - **Partial Supervision Label Budget:** Stratified `10%`, `25%`, `50%`, `100%` training label sweeps.
  - **Wilcoxon Signed-Rank Tests & CPU Wall-Clock Runtime Benchmarks.**
- **Springer Nature Manuscript (`paper content/`):** Complete LaTeX source (`sn-article.tex`), BibTeX (`sn-bibliography.bib`), figures (`paper content/figures/`), and compiled 33-page PDF (`sn-article.pdf`).

---

## Fast Start

Checkout `run.sh` for ready-to-run benchmark commands, or run `runner.py` directly:

```bash
# Compound (Synthetic, 6 clusters)
python runner.py --model gothic --run_id compound_ID001 --dataset compound \
  --seed 42 --train_fraction 0.8 --split_strategy balanced \
  --n_micro 91 --kmeans_n_init 50 --kmeans_max_iter 500 \
  --dist_quantile 0.3 --b_boundary 5 --d_model 32 --n_heads 4 \
  --attn_hidden 64 --n_transformer_layers 2 --train_epochs 2000 \
  --lr 0.001 --weight_decay 0.0001 --k_target 6 --data_root datasets --out_dir outputs/gothic/synthetic

# Wine (Real, 3 clusters) with optional graph stabilization (--min_knn 4 --prob_floor 0.5)
python runner.py --model gothic --run_id wine_ID001 --dataset wine \
  --seed 42 --train_fraction 0.8 --split_strategy balanced \
  --n_micro 5 --kmeans_n_init 50 --kmeans_max_iter 500 \
  --dist_quantile 0.6 --min_knn 4 --prob_floor 0.5 --b_boundary 5 \
  --d_model 128 --n_heads 2 --attn_hidden 64 --n_transformer_layers 3 \
  --train_epochs 2000 --lr 0.003 --weight_decay 0.001 --k_target 3 \
  --data_root datasets --out_dir outputs/gothic/real
```

---

## Supported Models (`runner.py --model ...`)

| Family | Models |
|---|---|
| **Proposed** | `gothic` |
| **Centroid / Graph** | `kmeans`, `spectral` |
| **Density-Based** | `dbscan`, `hdbscan`, `insdpc`, `amd_dbscan`, `mdbscan` |
| **Deep / GNN** | `idec`, `gnn`, `gnn_contrastive` |
| **Granular-Ball (`experiments/`)** | `GBSC`, `GB-DP`, `GBC` |
| **Supervised / Ablation (`experiments/`)** | `Seeded-KMeans`, `NCA+KMeans`, `Sup-MLP`, `Sup-PairMLP` |

---

## Supported Datasets (`20` Total)

- **Synthetic (`datasets/synthetic/`, 9):** `compound`, `aggregation`, `d31`, `flame`, `jain`, `pathbased`, `r15` (SIPU), `noisy_circles`, `noisy_moons` (`scikit-learn`).
- **Real (`datasets/real/`, 11):** `breast_cancer`, `iris`, `wine`, `digits`, `olivetti_faces` (`scikit-learn`), plus `seeds`, `banknote`, `ionosphere`, `vehicle`, `segment`, `pendigits` (OpenML).

Download or materialize datasets locally via:

```bash
python dataset.py                       # all 20 datasets
python dataset.py --datasets compound pendigits
```

---

## Key Benchmark Highlights (20-Dataset Mean)

| Method | Supervision | Mean NMI | Mean ARI | Mean ACC |
|---|---|---|---|---|
| **GOTHIC (Tuned, Bal.)** | Edge targets (train only) | **0.94** | **0.90** | **0.96** |
| **GOTHIC-Fixed+kNN** (5-seed Bal. / Rand) | Single rule, $k_{\min}=4$ | — | 0.83 / 0.77 | 0.91 / 0.89 |
| **Sup-PairMLP** (No-Transformer Ablation) | Edge targets (train only) | 0.91 | 0.86 | 0.93 |
| **GBSC** (TKDE 2023) | Unsupervised | 0.62 | 0.52 | 0.73 |
| **GB-DP** (TNNLS 2023) | Unsupervised | 0.57 | 0.44 | 0.71 |
| **Seeded-KMeans** | Semi-supervised | 0.66 | 0.60 | 0.81 |
| **NCA+KMeans** | Supervised | 0.67 | 0.62 | 0.82 |

- **Statistical significance (Wilcoxon signed-rank, 20 datasets):** GOTHIC significantly outperforms all 10 core unsupervised baselines ($p \le 3.27 \times 10^{-4}$), all 3 granular-ball baselines ($p \le 4.91 \times 10^{-4}$), `Seeded-KMeans` ($p \le 6.98 \times 10^{-4}$), `NCA+KMeans` ($p \le 2.09 \times 10^{-3}$), and `Sup-PairMLP` ($p = 0.0398$ NMI / $0.0216$ ACC).
- **CPU Scalability (`pendigits`, $N=10{,}992$):** Runs end-to-end in `50.94s` on CPU (vs. `>150s` timeouts for Spectral Clustering and Contrastive GNN).

---

## Project Structure

```text
GOTHIC/
  helper.py, dataset.py, loader.py     # Dataset downloading/loading & metrics
  gothic_model.py                      # GOTHIC Transformer merge-policy model (--min_knn, --prob_floor)
  *_model.py                           # Unsupervised baseline models
  runner.py, run.sh, ablation_study.py # Benchmark & ablation entry points
  results_summary.csv                  # Consolidated 20-dataset summary CSV
  datasets/                            # Synthetic & real datasets (20 total)
  outputs/ & visualizations/           # Per-run metrics and transparent PNG figures
  experiments/                         # Extended benchmark, robustness, statistical, and figure scripts
    results/                           # Precomputed JSON summaries
  paper content/
    figures/                           # Manuscript figures
    sn-article-template/               # Springer Nature LaTeX source & compiled 33-page PDF
```

---

## Extended Experiments & Manuscript Build

```bash
# Extended benchmarks & figures (Python 3.9+, pip install -r requirements.txt)
python experiments/run_supervised_baselines.py
python experiments/run_final_paper_experiments.py
python experiments/generate_paper_figures.py
python experiments/generate_upgrade_figures.py

# Note: For Granular-Ball baselines (`experiments/run_new_gb_baselines.py`),
# place upstream GBC / GBSC / GB-DP modules under `experiments/external_baselines/`.

# Compile manuscript PDF
cd "paper content/sn-article-template"
pdflatex sn-article.tex && bibtex sn-article && pdflatex sn-article.tex && pdflatex sn-article.tex
```
