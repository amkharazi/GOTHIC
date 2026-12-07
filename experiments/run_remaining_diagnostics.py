import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(4)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_DIR = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRATCH_DIR))

from loader import load_dataset
from gothic_model import train_test_split_with_strategy
from run_3_diagnostics import (
    DATASET_CFGS,
    run_gothic_core,
    run_kmeans,
    run_sup_mlp,
)


def exp3_fixed_and_runtime():
    print("\n" + "=" * 70)
    print("EXPERIMENT 3A-SCALED: GOTHIC-Fixed (StandardScaler + n_micro rule + q=0.5, L=2)")
    print("=" * 70)
    fixed_scaled = {}
    for cfg in DATASET_CFGS:
        name, k_target, *_ = cfg
        X, y = load_dataset(name, base_dir=str(REPO_ROOT / "datasets"))
        X = X.astype(np.float32)
        y = y.astype(int)
        X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="balanced", seed=42)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
        X_te_s = scaler.transform(X_te).astype(np.float32)

        n_micro_fixed = min(80, max(k_target * 2, int(0.10 * len(X_tr))))
        n_micro_fixed = min(n_micro_fixed, max(k_target + 1, len(X_tr) // 3))

        m_fix = run_gothic_core(
            X_tr_s, y_tr, X_te_s, y_te,
            k_target=k_target, n_micro=n_micro_fixed, q=0.50, b_boundary=5,
            d_model=32, n_heads=4, attn_hidden=64, n_layers=2, lr=1e-3, wd=1e-4,
            reduce_dim="auto", pca_dim=128, seed=42, epochs=2000, use_transformer=True
        )
        fixed_scaled[name] = m_fix
        print(
            f"[FIXED-SCALED] {name:14s} (n_micro={n_micro_fixed:3d}, q=0.50, L=2) | "
            f"NMI={m_fix['nmi']:.3f} ARI={m_fix['ari']:.3f} ACC={m_fix['acc']:.3f}"
        )

    print("\n" + "=" * 70)
    print("EXPERIMENT 3B: Systematic CPU Runtime Benchmark (seconds)")
    print("=" * 70)
    runtime_datasets = ["compound", "jain", "wine", "breast_cancer", "digits", "olivetti_faces", "segment", "pendigits"]
    runtime_results = {}
    cfg_map = {c[0]: c for c in DATASET_CFGS}

    for ds in runtime_datasets:
        _, k_target, n_micro, q, b_bnd, d_model, n_heads, attn_hid, n_layers, lr, wd, red_dim, pca_dim = cfg_map[ds]
        X, y = load_dataset(ds, base_dir=str(REPO_ROOT / "datasets"))
        X = X.astype(np.float32)
        y = y.astype(int)
        X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="balanced", seed=42)

        rt = {}
        t0 = time.perf_counter()
        run_gothic_core(
            X_tr, y_tr, X_te, y_te,
            k_target, n_micro, q, b_bnd, d_model, n_heads, attn_hid, n_layers, lr, wd,
            reduce_dim=red_dim, pca_dim=pca_dim, seed=42, epochs=2000, use_transformer=True
        )
        rt["gothic"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        run_kmeans(X_tr, y_tr, X_te, y_te, k_target, seed=42)
        rt["kmeans"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        run_sup_mlp(X_tr, y_tr, X_te, y_te, k_target, seed=42)
        rt["sup_mlp"] = time.perf_counter() - t0

        with tempfile.TemporaryDirectory() as tmpd:
            os.symlink(str(REPO_ROOT / "datasets"), Path(tmpd) / "datasets")
            tmp_out = Path(tmpd) / "out"
            for mname, script in [
                ("spectral", "spectral_model.py"),
                ("hdbscan", "hdbscan_model.py"),
                ("idec", "idec_model.py"),
                ("gnn_contrastive", "gnn_contrastive_model.py"),
            ]:
                cmd = [
                    sys.executable,
                    str(REPO_ROOT / script),
                    "--dataset", ds, "--seed", "42", "--train_fraction", "0.8",
                    "--split_strategy", "balanced",
                    "--data_root", "datasets",
                    "--out_dir", str(tmp_out),
                    "--run_id", f"rt_{ds}_{mname}",
                ]
                if mname in ("spectral", "idec"):
                    cmd += ["--k_target", str(k_target)]
                t0 = time.perf_counter()
                try:
                    subprocess.run(cmd, cwd=tmpd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=150)
                    rt[mname] = time.perf_counter() - t0
                except subprocess.TimeoutExpired:
                    rt[mname] = None

        runtime_results[ds] = rt
        fmt = lambda v: f"{v:.2f}s" if v is not None else ">150s"
        print(
            f"[RUNTIME] {ds:14s} (N={len(X):5d}, d={X.shape[1]:4d}) | "
            f"GOTHIC={fmt(rt['gothic'])} | KMeans={fmt(rt['kmeans'])} | "
            f"HDBSCAN={fmt(rt['hdbscan'])} | Spectral={fmt(rt['spectral'])} | "
            f"IDEC={fmt(rt['idec'])} | CGNN={fmt(rt['gnn_contrastive'])} | SupMLP={fmt(rt['sup_mlp'])}"
        )

    out_path = SCRATCH_DIR / "diag_exp3_fixed_runtime.json"
    with open(out_path, "w") as f:
        json.dump({"fixed_scaled": fixed_scaled, "runtime": runtime_results}, f, indent=2)
    print(f"[SAVED] {out_path}")


def exp1_multiseed_splits():
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Multi-Seed Evaluation (seeds=[42, 0, 1, 2, 3])")
    print("Comparing RANDOM 80/20 split vs BALANCED split across all 20 datasets")
    print("=" * 70)
    results = {}

    for strategy, seeds in [("random", [42, 0, 1, 2, 3]), ("balanced", [42, 0, 1])]:
        print(f"\n--- Split Strategy: {strategy.upper()} (seeds={seeds}) ---")
        results[strategy] = {}
        for cfg in DATASET_CFGS:
            name, k_target, n_micro, q, b_bnd, d_model, n_heads, attn_hid, n_layers, lr, wd, red_dim, pca_dim = cfg
            X, y = load_dataset(name, base_dir=str(REPO_ROOT / "datasets"))
            X = X.astype(np.float32)
            y = y.astype(int)

            res_ds = {"gothic": [], "kmeans": [], "sup_mlp": []}
            for s in seeds:
                X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy=strategy, seed=s)
                m_g = run_gothic_core(
                    X_tr, y_tr, X_te, y_te,
                    k_target, min(n_micro, len(X_tr)), q, b_bnd, d_model, n_heads, attn_hid, n_layers, lr, wd,
                    reduce_dim=red_dim, pca_dim=pca_dim, seed=s, epochs=1500, use_transformer=True
                )
                res_ds["gothic"].append(m_g)
                res_ds["kmeans"].append(run_kmeans(X_tr, y_tr, X_te, y_te, k_target, seed=s))
                res_ds["sup_mlp"].append(run_sup_mlp(X_tr, y_tr, X_te, y_te, k_target, seed=s))

            summary = {
                meth: {
                    m: {"mean": float(np.mean([r[m] for r in runs])), "std": float(np.std([r[m] for r in runs]))}
                    for m in ["nmi", "ari", "acc"]
                }
                for meth, runs in res_ds.items()
            }
            results[strategy][name] = summary
            g, km, sm = summary["gothic"], summary["kmeans"], summary["sup_mlp"]
            print(
                f"[{strategy.upper():8s}] {name:14s} | "
                f"GOTHIC ACC={g['acc']['mean']:.3f}±{g['acc']['std']:.3f} ARI={g['ari']['mean']:.3f}±{g['ari']['std']:.3f} | "
                f"KMeans ACC={km['acc']['mean']:.3f}±{km['acc']['std']:.3f} | "
                f"SupMLP ACC={sm['acc']['mean']:.3f}±{sm['acc']['std']:.3f}"
            )

        out_path = SCRATCH_DIR / "diag_exp1_multiseed_splits.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[SAVED INTERMEDIATE] {out_path}")


if __name__ == "__main__":
    exp3_fixed_and_runtime()
    exp1_multiseed_splits()
