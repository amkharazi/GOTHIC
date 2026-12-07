import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import pairwise_distances

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_DIR = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRATCH_DIR))

from loader import load_dataset
from helper import set_seed
from gothic_model import (
    train_test_split_with_strategy,
    FeaturePreprocessor,
    PairTransformerNet,
)
from run_3_diagnostics import (
    DATASET_CFGS,
    eval_metrics,
    run_kmeans,
    run_sup_mlp,
    silent_build_mc,
    silent_build_edges,
    train_scorer,
)


def run_fixed_variant(X_tr, y_tr, X_te, y_te, k_target, seed, min_knn, prob_floor):
    import io, contextlib
    from gothic_model import build_edges_with_pair_features, merge_micro_clusters_learned

    set_seed(seed)
    pre = FeaturePreprocessor(reduce_dim="auto", pca_trigger_dim=100, pca_dim=128, seed=seed)
    X_tr_u = pre.fit_transform_train(X_tr)
    X_te_u = pre.transform_test(X_te)

    n_micro = min(60, max(k_target * 3, int(0.10 * len(X_tr_u))))
    n_micro = min(n_micro, max(k_target + 2, len(X_tr_u) // 3))

    mc = silent_build_mc(X_tr_u, y_tr, n_micro, seed, b_boundary=5)
    with contextlib.redirect_stdout(io.StringIO()):
        edge_list, _, pair_extra = build_edges_with_pair_features(
            mc["micro_features"], mc["micro_border_indices"], X_tr_u, dist_quantile=0.35, min_knn=min_knn
        )
    if len(edge_list) == 0:
        with contextlib.redirect_stdout(io.StringIO()):
            edge_list, _, pair_extra = build_edges_with_pair_features(
                mc["micro_features"], mc["micro_border_indices"], X_tr_u, dist_quantile=0.5, min_knn=min_knn
            )

    model = PairTransformerNet(
        input_dim=mc["micro_features"].shape[1], d_model=32, n_heads=4, hidden_dim=64, n_layers=2,
        pair_extra_dim=pair_extra.shape[1] if pair_extra.size else 0,
    )
    model = train_scorer(model, mc["micro_features"], mc["micro_major_labels"], edge_list, pair_extra, epochs=1500, lr=1e-3, wd=1e-4)

    with contextlib.redirect_stdout(io.StringIO()):
        m2m = merge_micro_clusters_learned(
            mc["micro_features"], edge_list, pair_extra, model, torch.device("cpu"),
            k_target=k_target, prob_floor=prob_floor,
        )
    centroids_eff = mc["kmeans"].cluster_centers_[mc["new_to_orig"]]
    preds = m2m[pairwise_distances(X_te_u, centroids_eff).argmin(axis=1)]
    return eval_metrics(y_te, preds)


def eval_dataset_worker(cfg):
    torch.set_num_threads(1)
    name, k_target, *_ = cfg
    X, y = load_dataset(name, base_dir=str(REPO_ROOT / "datasets"))
    X, y = X.astype(np.float32), y.astype(int)

    # 1. Fixed+kNN on 5 random seeds
    runs_knn_rand = []
    for s in [42, 0, 1, 2, 3]:
        X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="random", seed=s)
        runs_knn_rand.append(run_fixed_variant(X_tr, y_tr, X_te, y_te, k_target, s, min_knn=4, prob_floor=0.5))

    # 2. Fixed+kNN vs Fixed-Naive on balanced (seed=42)
    X_tr_b, X_te_b, y_tr_b, y_te_b, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="balanced", seed=42)
    bal_knn = run_fixed_variant(X_tr_b, y_tr_b, X_te_b, y_te_b, k_target, 42, min_knn=4, prob_floor=0.5)
    bal_naive = run_fixed_variant(X_tr_b, y_tr_b, X_te_b, y_te_b, k_target, 42, min_knn=0, prob_floor=0.0)

    summary = {
        "fixed_knn_random5": {
            m: {"mean": float(np.mean([r[m] for r in runs_knn_rand])), "std": float(np.std([r[m] for r in runs_knn_rand]))}
            for m in ["nmi", "ari", "acc"]
        },
        "fixed_knn_balanced42": bal_knn,
        "fixed_naive_balanced42": bal_naive,
    }
    return name, summary


def measure_pendigits_runtime():
    torch.set_num_threads(4)
    ds = "pendigits"
    k_target = 10
    X, y = load_dataset(ds, base_dir=str(REPO_ROOT / "datasets"))
    X, y = X.astype(np.float32), y.astype(int)
    X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="balanced", seed=42)

    rt = {}
    t0 = time.perf_counter()
    run_kmeans(X_tr, y_tr, X_te, y_te, k_target, seed=42)
    rt["kmeans"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    run_sup_mlp(X_tr, y_tr, X_te, y_te, k_target, seed=42)
    rt["sup_mlp"] = time.perf_counter() - t0

    with tempfile.TemporaryDirectory() as tmpd:
        os.symlink(str(REPO_ROOT / "datasets"), Path(tmpd) / "datasets")
        tmp_out = Path(tmpd) / "out"
        # Full GOTHIC script on pendigits (seed 42 official config)
        cmd_g = [
            sys.executable, str(REPO_ROOT / "gothic_model.py"),
            "--dataset", ds, "--seed", "42", "--train_fraction", "0.8", "--split_strategy", "balanced",
            "--n_micro", "120", "--dist_quantile", "0.4", "--n_transformer_layers", "4",
            "--k_target", "10", "--data_root", "datasets", "--out_dir", str(tmp_out), "--run_id", "rt_pendigits_gothic",
        ]
        t0 = time.perf_counter()
        subprocess.run(cmd_g, cwd=tmpd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
        rt["gothic"] = time.perf_counter() - t0

        for mname, script in [
            ("hdbscan", "hdbscan_model.py"),
            ("idec", "idec_model.py"),
            ("gnn_contrastive", "gnn_contrastive_model.py"),
            ("spectral", "spectral_model.py"),
        ]:
            cmd = [
                sys.executable, str(REPO_ROOT / script),
                "--dataset", ds, "--seed", "42", "--train_fraction", "0.8", "--split_strategy", "balanced",
                "--data_root", "datasets", "--out_dir", str(tmp_out), "--run_id", f"rt_{ds}_{mname}",
            ]
            if mname in ("spectral", "idec"):
                cmd += ["--k_target", str(k_target)]
            t0 = time.perf_counter()
            try:
                subprocess.run(cmd, cwd=tmpd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=150)
                rt[mname] = time.perf_counter() - t0
            except subprocess.TimeoutExpired:
                rt[mname] = None
    return rt


def compute_wilcoxon_tests():
    # Load official 20-dataset CSV results + supervised baselines
    rows = {}
    with open(REPO_ROOT / "results_summary.csv") as f:
        for r in csv.DictReader(f):
            rows[(r["dataset"], r["model"])] = r
    with open(SCRATCH_DIR / "supervised_baselines.json") as f:
        sup = json.load(f)

    ds_list = [c[0] for c in DATASET_CFGS]
    unsuper = ["kmeans", "hdbscan", "dbscan", "insdpc", "amd_dbscan", "mdbscan", "idec", "gnn", "gnn_contrastive"]
    stats = {}
    for metric in ["nmi", "ari", "acc"]:
        stats[metric] = {}
        g_vals = np.array([float(rows[(d, "gothic")][f"test_{metric}"]) for d in ds_list])
        for b in unsuper:
            b_vals = np.array([float(rows[(d, b)][f"test_{metric}"]) for d in ds_list])
            stat, p = wilcoxon(g_vals, b_vals, alternative="greater")
            stats[metric][b] = {"gothic_mean": float(g_vals.mean()), "base_mean": float(b_vals.mean()), "p_value": float(p)}
        # spectral (19 datasets, excluding pendigits)
        ds19 = [d for d in ds_list if d != "pendigits"]
        g19 = np.array([float(rows[(d, "gothic")][f"test_{metric}"]) for d in ds19])
        s19 = np.array([float(rows[(d, "spectral")][f"test_{metric}"]) for d in ds19])
        _, p19 = wilcoxon(g19, s19, alternative="greater")
        stats[metric]["spectral_19"] = {"gothic_mean": float(g19.mean()), "base_mean": float(s19.mean()), "p_value": float(p19)}

        # supervised clustering baselines
        for b_sup in ["seeded_kmeans", "nca_kmeans", "sup_pairmlp"]:
            b_vals = np.array([float(sup[d][b_sup][metric]) for d in ds_list])
            _, p_s = wilcoxon(g_vals, b_vals, alternative="greater")
            stats[metric][b_sup] = {"gothic_mean": float(g_vals.mean()), "base_mean": float(b_vals.mean()), "p_value": float(p_s)}
    return stats


def main():
    print("=== Running 20-dataset GOTHIC-Fixed (kNN-stabilized, 5 random seeds + balanced seed=42) ===")
    fixed_all = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(eval_dataset_worker, cfg) for cfg in DATASET_CFGS]
        for fut in as_completed(futs):
            name, summary = fut.result()
            fixed_all[name] = summary
            r5 = summary["fixed_knn_random5"]
            bk = summary["fixed_knn_balanced42"]
            bn = summary["fixed_naive_balanced42"]
            print(
                f"[FIXED-UPG] {name:14s} | Rand5 ACC={r5['acc']['mean']:.3f}±{r5['acc']['std']:.3f} ARI={r5['ari']['mean']:.3f} | "
                f"Bal+kNN ACC={bk['acc']:.3f} ARI={bk['ari']:.3f} | BalNaive ACC={bn['acc']:.3f} ARI={bn['ari']:.3f}",
                flush=True,
            )

    print("\n=== Measuring pendigits CPU runtime ===")
    pend_rt = measure_pendigits_runtime()
    print(f"[PENDIGITS RUNTIME] {pend_rt}", flush=True)

    print("\n=== Computing Wilcoxon signed-rank tests (20 datasets) ===")
    w_stats = compute_wilcoxon_tests()
    for b, v in w_stats["acc"].items():
        print(f"  GOTHIC vs {b:15s}: {v['gothic_mean']:.4f} vs {v['base_mean']:.4f} | p={v['p_value']:.2e}")

    out_path = SCRATCH_DIR / "final_paper_upgrades.json"
    with open(out_path, "w") as f:
        json.dump({"fixed_all": fixed_all, "pendigits_runtime": pend_rt, "wilcoxon": w_stats}, f, indent=2)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
