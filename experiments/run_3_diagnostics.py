import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
    pairwise_distances,
)
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(4)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_DIR = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(REPO_ROOT))

from loader import load_dataset
from helper import set_seed, clustering_accuracy_with_map
from gothic_model import (
    train_test_split_with_strategy,
    FeaturePreprocessor,
    build_micro_clusters,
    build_edges_with_pair_features,
    PairTransformerNet,
    merge_micro_clusters_learned,
)

DATASET_CFGS = [
    ("compound",       6,  91,  0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("aggregation",    7,  120, 0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("d31",            31, 85,  0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("flame",          2,  25,  0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("jain",           2,  50,  0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("noisy_circles",  2,  100, 0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("noisy_moons",    2,  100, 0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("pathbased",      3,  80,  0.15, 20, 64,  4, 64,  3, 2e-3, 1e-6, "none", 64),
    ("r15",            15, 45,  0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("wine",           3,  5,   0.60, 5,  128, 2, 64,  3, 3e-3, 1e-3, "none", 64),
    ("iris",           3,  70,  0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("breast_cancer",  2,  15,  0.90, 5,  96,  8, 256, 1, 3e-4, 1e-4, "none", 64),
    ("digits",         10, 120, 0.40, 5,  32,  4, 64,  4, 1e-3, 1e-4, "none", 64),
    ("olivetti_faces", 40, 120, 0.40, 5,  32,  4, 64,  4, 1e-3, 1e-4, "pca",  128),
    ("seeds",          3,  30,  0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("banknote",       2,  25,  0.30, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("ionosphere",     2,  10,  0.90, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("vehicle",        4,  30,  0.40, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("segment",        7,  60,  0.80, 5,  32,  4, 64,  2, 1e-3, 1e-4, "none", 64),
    ("pendigits",      10, 120, 0.40, 5,  32,  4, 64,  4, 1e-3, 1e-4, "none", 64),
]


def eval_metrics(y_true, y_pred):
    nmi = float(normalized_mutual_info_score(y_true, y_pred))
    ami = float(adjusted_mutual_info_score(y_true, y_pred))
    ari = float(adjusted_rand_score(y_true, y_pred))
    fmi = float(fowlkes_mallows_score(y_true, y_pred))
    acc, _ = clustering_accuracy_with_map(y_true, y_pred)
    return dict(nmi=nmi, fmi=fmi, ari=ari, ami=ami, acc=float(acc))


class PairMLPNoTransfNet(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 32, hidden_dim: int = 64, pair_extra_dim: int = 0):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        in_dim = 4 * d_model + int(pair_extra_dim)
        self.pair_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, node_features, pair_idx, pair_extra=None):
        h = torch.relu(self.proj(node_features))
        hi = h[pair_idx[:, 0]]
        hj = h[pair_idx[:, 1]]
        z = torch.cat([hi, hj, torch.abs(hi - hj), hi * hj], dim=1)
        if pair_extra is not None:
            z = torch.cat([z, pair_extra], dim=1)
        return self.pair_mlp(z).squeeze(1)


def train_scorer(model, micro_features, micro_major_labels, edge_list, pair_extra, epochs=2000, lr=1e-3, wd=1e-4):
    X_nodes = torch.tensor(micro_features, dtype=torch.float32)
    pair_idx = torch.tensor(edge_list, dtype=torch.long)
    pair_extra_t = torch.tensor(pair_extra, dtype=torch.float32) if pair_extra.size else None
    y_pairs = torch.tensor((micro_major_labels[edge_list[:, 0]] == micro_major_labels[edge_list[:, 1]]).astype(np.float32))

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    crit = nn.BCEWithLogitsLoss()
    best_acc, best_loss, best_state = -1.0, float("inf"), None

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(X_nodes, pair_idx, pair_extra_t)
        loss = crit(logits, y_pairs)
        loss.backward()
        opt.step()
        with torch.no_grad():
            preds = (torch.sigmoid(logits) >= 0.5).float()
            acc = (preds == y_pairs).float().mean().item()
            lv = float(loss.item())
        if (acc > best_acc) or (math.isclose(acc, best_acc) and lv < best_loss):
            best_acc, best_loss = acc, lv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def silent_merge(micro_features, edge_list, pair_extra, model, k_target):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        return merge_micro_clusters_learned(
            micro_features, edge_list, pair_extra, model, torch.device("cpu"), k_target=k_target
        )


def silent_build_mc(X_tr_u, y_tr, n_micro, seed, b_boundary=5):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        mc = build_micro_clusters(
            X_train_use=X_tr_u, y_train=y_tr, n_micro=n_micro,
            seed=seed, kmeans_n_init=50, kmeans_max_iter=500, b_boundary=b_boundary, max_density_dim=64,
        )
    return mc


def silent_build_edges(micro_features, micro_border_indices, X_tr_u, q):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        return build_edges_with_pair_features(micro_features, micro_border_indices, X_tr_u, dist_quantile=q)


def run_gothic_core(
    X_tr, y_tr, X_te, y_te,
    k_target, n_micro, q, b_boundary, d_model, n_heads, attn_hidden, n_layers, lr, wd,
    reduce_dim="none", pca_dim=64, seed=42, epochs=2000, use_transformer=True
):
    set_seed(seed)
    pre = FeaturePreprocessor(reduce_dim=reduce_dim, pca_trigger_dim=100, pca_dim=pca_dim, seed=seed)
    X_tr_u = pre.fit_transform_train(X_tr)
    X_te_u = pre.transform_test(X_te)

    mc = silent_build_mc(X_tr_u, y_tr, n_micro, seed, b_boundary)
    edge_list, _, pair_extra = silent_build_edges(mc["micro_features"], mc["micro_border_indices"], X_tr_u, q)
    if len(edge_list) == 0:
        edge_list, _, pair_extra = silent_build_edges(mc["micro_features"], mc["micro_border_indices"], X_tr_u, max(q, 0.5))

    if use_transformer:
        model = PairTransformerNet(
            input_dim=mc["micro_features"].shape[1],
            d_model=d_model, n_heads=n_heads, hidden_dim=attn_hidden, n_layers=n_layers,
            pair_extra_dim=pair_extra.shape[1] if pair_extra.size else 0,
        )
    else:
        model = PairMLPNoTransfNet(
            input_dim=mc["micro_features"].shape[1],
            d_model=d_model, hidden_dim=attn_hidden,
            pair_extra_dim=pair_extra.shape[1] if pair_extra.size else 0,
        )

    model = train_scorer(model, mc["micro_features"], mc["micro_major_labels"], edge_list, pair_extra, epochs=epochs, lr=lr, wd=wd)
    micro_to_macro = silent_merge(mc["micro_features"], edge_list, pair_extra, model, k_target)

    centroids_eff = mc["kmeans"].cluster_centers_[mc["new_to_orig"]]
    nearest_te = pairwise_distances(X_te_u, centroids_eff).argmin(axis=1)
    y_pred_te = micro_to_macro[nearest_te]
    return eval_metrics(y_te, y_pred_te)


def run_sup_mlp(X_tr, y_tr, X_te, y_te, k_target, seed=42):
    set_seed(seed)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_tr).astype(np.float32)
    Xte_s = scaler.transform(X_te).astype(np.float32)
    _, y_idx = np.unique(y_tr, return_inverse=True)

    model = nn.Sequential(
        nn.Linear(Xtr_s.shape[1], 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, k_target),
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    X_t = torch.tensor(Xtr_s)
    y_t = torch.tensor(y_idx, dtype=torch.long)
    model.train()
    for _ in range(500):
        opt.zero_grad()
        loss = crit(model(X_t), y_t)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(Xte_s)).argmax(dim=1).numpy()
    return eval_metrics(y_te, preds)


def run_kmeans(X_tr, y_tr, X_te, y_te, k_target, seed=42):
    km = KMeans(n_clusters=k_target, n_init=50, max_iter=500, random_state=seed)
    km.fit(X_tr)
    preds = km.predict(X_te)
    return eval_metrics(y_te, preds)


# ============================================================
# EXPERIMENT 2: Open-Set / Unseen-Class Clustering
# ============================================================
def exp2_unseen_classes():
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Open-Set / Unseen-Class Clustering (Disjoint Train vs Test Classes)")
    print("=" * 70)
    open_set_specs = [
        ("aggregation",    [0, 1, 2, 3],       [4, 5, 6],          (60, 0.35, 32, 4, 64, 2, "none", 64)),
        ("compound",       [0, 1, 2, 3],       [4, 5],             (50, 0.35, 32, 4, 64, 2, "none", 64)),
        ("d31",            list(range(21)),    list(range(21, 31)),(65, 0.30, 32, 4, 64, 2, "none", 64)),
        ("r15",            list(range(10)),    list(range(10, 15)),(40, 0.30, 32, 4, 64, 2, "none", 64)),
        ("digits",         list(range(7)),     [7, 8, 9],          (80, 0.40, 32, 4, 64, 4, "none", 64)),
        ("pendigits",      list(range(7)),     [7, 8, 9],          (80, 0.40, 32, 4, 64, 4, "none", 64)),
        ("segment",        [0, 1, 2, 3],       [4, 5, 6],          (50, 0.70, 32, 4, 64, 2, "none", 64)),
        ("olivetti_faces", list(range(30)),    list(range(30, 40)),(90, 0.40, 32, 4, 64, 4, "pca",  128)),
    ]
    seeds = [42, 0, 1]
    results = {}

    for name, seen_cls, unseen_cls, (n_micro_tr, q, d_m, n_h, a_hid, n_l, red_dim, pca_dim) in open_set_specs:
        X, y = load_dataset(name, base_dir=str(REPO_ROOT / "datasets"))
        X = X.astype(np.float32)
        y = y.astype(int)
        X_tr_raw, y_tr = X[np.isin(y, seen_cls)], y[np.isin(y, seen_cls)]
        X_te_raw, y_te = X[np.isin(y, unseen_cls)], y[np.isin(y, unseen_cls)]
        k_unseen = len(np.unique(y_te))

        runs = {"gothic_openset": [], "pairmlp_openset": [], "sup_mlp_openset": [], "kmeans_unseen": []}
        for s in seeds:
            set_seed(s)
            pre = FeaturePreprocessor(reduce_dim=red_dim, pca_trigger_dim=100, pca_dim=pca_dim, seed=s)
            X_tr_u = pre.fit_transform_train(X_tr_raw)
            X_te_u = pre.transform_test(X_te_raw)

            mc_tr = silent_build_mc(X_tr_u, y_tr, min(n_micro_tr, len(X_tr_u) // 2), s)
            e_tr, _, pe_tr = silent_build_edges(mc_tr["micro_features"], mc_tr["micro_border_indices"], X_tr_u, q)

            model_g = PairTransformerNet(
                input_dim=mc_tr["micro_features"].shape[1], d_model=d_m, n_heads=n_h,
                hidden_dim=a_hid, n_layers=n_l, pair_extra_dim=pe_tr.shape[1] if pe_tr.size else 0
            )
            model_g = train_scorer(model_g, mc_tr["micro_features"], mc_tr["micro_major_labels"], e_tr, pe_tr, epochs=1500)

            model_p = PairMLPNoTransfNet(
                input_dim=mc_tr["micro_features"].shape[1], d_model=d_m,
                hidden_dim=a_hid, pair_extra_dim=pe_tr.shape[1] if pe_tr.size else 0
            )
            model_p = train_scorer(model_p, mc_tr["micro_features"], mc_tr["micro_major_labels"], e_tr, pe_tr, epochs=1500)

            n_micro_te = max(k_unseen * 3, min(n_micro_tr, len(X_te_u) // 4))
            n_micro_te = min(n_micro_te, max(k_unseen + 2, len(X_te_u) // 2))
            mc_te = silent_build_mc(X_te_u, np.zeros(len(X_te_u), dtype=int), n_micro_te, s)
            e_te, _, pe_te = silent_build_edges(mc_te["micro_features"], mc_te["micro_border_indices"], X_te_u, q)
            if len(e_te) == 0:
                e_te, _, pe_te = silent_build_edges(mc_te["micro_features"], mc_te["micro_border_indices"], X_te_u, 0.5)

            centroids_te = mc_te["kmeans"].cluster_centers_[mc_te["new_to_orig"]]
            nearest_te = pairwise_distances(X_te_u, centroids_te).argmin(axis=1)

            m2m_g = silent_merge(mc_te["micro_features"], e_te, pe_te, model_g, k_unseen)
            runs["gothic_openset"].append(eval_metrics(y_te, m2m_g[nearest_te]))

            m2m_p = silent_merge(mc_te["micro_features"], e_te, pe_te, model_p, k_unseen)
            runs["pairmlp_openset"].append(eval_metrics(y_te, m2m_p[nearest_te]))

            runs["sup_mlp_openset"].append(run_sup_mlp(X_tr_raw, y_tr, X_te_raw, y_te, len(seen_cls), seed=s))

            km = KMeans(n_clusters=k_unseen, n_init=50, max_iter=500, random_state=s)
            runs["kmeans_unseen"].append(eval_metrics(y_te, km.fit_predict(X_te_u)))

        summary = {
            meth: {
                m: {"mean": float(np.mean([r[m] for r in rlist])), "std": float(np.std([r[m] for r in rlist]))}
                for m in ["nmi", "ari", "acc"]
            }
            for meth, rlist in runs.items()
        }
        results[name] = summary
        print(
            f"[OPEN-SET] {name:14s} (K_seen={len(seen_cls):2d}->K_un={k_unseen:2d}) | "
            f"GOTHIC ARI={summary['gothic_openset']['ari']['mean']:.3f} ACC={summary['gothic_openset']['acc']['mean']:.3f} | "
            f"NoTransf ARI={summary['pairmlp_openset']['ari']['mean']:.3f} ACC={summary['pairmlp_openset']['acc']['mean']:.3f} | "
            f"KMeans ARI={summary['kmeans_unseen']['ari']['mean']:.3f} ACC={summary['kmeans_unseen']['acc']['mean']:.3f} | "
            f"SupMLP ARI={summary['sup_mlp_openset']['ari']['mean']:.3f} ACC={summary['sup_mlp_openset']['acc']['mean']:.3f}"
        )

    out_path = SCRATCH_DIR / "diag_exp2_openset.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[SAVED] {out_path}")
    return results


# ============================================================
# EXPERIMENT 3: GOTHIC-Fixed + Runtime Benchmark
# ============================================================
def exp3_fixed_and_runtime():
    print("\n" + "=" * 70)
    print("EXPERIMENT 3A: GOTHIC-Fixed (Single Shared Rule, NO per-dataset tuning)")
    print("=" * 70)
    fixed_results = {}
    for cfg in DATASET_CFGS:
        name, k_target, *_ = cfg
        X, y = load_dataset(name, base_dir=str(REPO_ROOT / "datasets"))
        X = X.astype(np.float32)
        y = y.astype(int)
        X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="balanced", seed=42)

        n_micro_fixed = min(80, max(k_target * 2, int(0.10 * len(X_tr))))
        n_micro_fixed = min(n_micro_fixed, max(k_target + 1, len(X_tr) // 3))

        t0 = time.perf_counter()
        m_fix = run_gothic_core(
            X_tr, y_tr, X_te, y_te,
            k_target=k_target, n_micro=n_micro_fixed, q=0.35, b_boundary=5,
            d_model=32, n_heads=4, attn_hidden=64, n_layers=2, lr=1e-3, wd=1e-4,
            reduce_dim="auto", pca_dim=128, seed=42, epochs=2000, use_transformer=True
        )
        dt = time.perf_counter() - t0
        fixed_results[name] = {**m_fix, "n_micro_fixed": int(n_micro_fixed), "time_s": float(dt)}
        print(
            f"[FIXED] {name:14s} (n_micro={n_micro_fixed:3d}, q=0.35, L=2) | "
            f"NMI={m_fix['nmi']:.3f} ARI={m_fix['ari']:.3f} ACC={m_fix['acc']:.3f} ({dt:.2f}s)"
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
                    "--data_root", str(REPO_ROOT / "datasets"),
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
        json.dump({"fixed": fixed_results, "runtime": runtime_results}, f, indent=2)
    print(f"[SAVED] {out_path}")


# ============================================================
# EXPERIMENT 1: Multi-Seed Evaluation (Random 80/20 vs Balanced)
# ============================================================
def exp1_multiseed_splits():
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Multi-Seed Evaluation (seeds=[42, 0, 1, 2, 3])")
    print("Comparing RANDOM 80/20 split vs BALANCED split across 20 datasets")
    print("=" * 70)
    seeds = [42, 0, 1, 2, 3]
    results = {}

    for strategy in ["random", "balanced"]:
        print(f"\n--- Split Strategy: {strategy.upper()} ---")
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
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    exp2_unseen_classes()
    exp3_fixed_and_runtime()
    exp1_multiseed_splits()
