import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, pairwise_distances
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_DIR = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRATCH_DIR))

from loader import load_dataset
from helper import set_seed, clustering_accuracy_with_map, UnionFind
from gothic_model import (
    train_test_split_with_strategy,
    FeaturePreprocessor,
    PairTransformerNet,
)
from run_3_diagnostics import DATASET_CFGS, eval_metrics, silent_build_mc, silent_build_edges, train_scorer


def build_connected_edges(micro_features, micro_border_indices, X_tr_u, q=0.35, min_k=3):
    """Add quantile edges PLUS min_k nearest neighbors per node so no micro-cluster is isolated."""
    d_use = X_tr_u.shape[1]
    centroids = micro_features[:, :d_use]
    log_density = micro_features[:, d_use + 3]
    D = pairwise_distances(centroids, metric="euclidean")
    K_eff = centroids.shape[0]
    iu = np.triu_indices(K_eff, k=1)
    thresh = float(np.quantile(D[iu], q)) if len(iu[0]) else 0.0

    edge_set = set()
    for i, j in zip(iu[0], iu[1]):
        if D[i, j] <= thresh:
            edge_set.add((int(i), int(j)))
    # Guarantee every node connects to at least min_k nearest neighbors
    k_use = min(min_k, K_eff - 1)
    for i in range(K_eff):
        nbrs = np.argsort(D[i])[1 : k_use + 1]
        for j in nbrs:
            a, b = min(i, int(j)), max(i, int(j))
            edge_set.add((a, b))

    edge_list, pair_extra = [], []
    for (i, j) in sorted(edge_set):
        center_dist = float(D[i, j])
        idx_i, idx_j = micro_border_indices[i], micro_border_indices[j]
        pts_i = X_tr_u[idx_i] if len(idx_i) else np.zeros((0, d_use), dtype=np.float32)
        pts_j = X_tr_u[idx_j] if len(idx_j) else np.zeros((0, d_use), dtype=np.float32)
        border_min_dist = center_dist if (len(pts_i) == 0 or len(pts_j) == 0) else float(pairwise_distances(pts_i, pts_j).min())
        ld_i, ld_j = float(log_density[i]), float(log_density[j])
        edge_list.append((i, j))
        pair_extra.append((center_dist, border_min_dist, abs(ld_i - ld_j), ld_i, ld_j))

    return np.array(edge_list, dtype=int), np.array(pair_extra, dtype=np.float32)


def merge_two_stage(micro_features, edge_list, pair_extra, model, k_target, prob_floor=0.5):
    """Merge confident learned pairs first (p >= prob_floor), then merge remaining components by score/distance."""
    K_eff = micro_features.shape[0]
    uf = UnionFind(K_eff)
    X_nodes = torch.tensor(micro_features, dtype=torch.float32)
    pair_idx = torch.tensor(edge_list, dtype=torch.long)
    pe_t = torch.tensor(pair_extra, dtype=torch.float32) if pair_extra.size else None
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_nodes, pair_idx, pe_t)).numpy()

    order = np.argsort(-probs)
    # Stage 1: only confident merges (probs >= prob_floor)
    for idx in order:
        if probs[idx] < prob_floor or uf.set_count <= k_target:
            break
        i, j = edge_list[idx]
        uf.union(int(i), int(j))
    # Stage 2: if still > k_target, merge remaining graph edges in descending prob
    for idx in order:
        if uf.set_count <= k_target:
            break
        i, j = edge_list[idx]
        uf.union(int(i), int(j))
    # Stage 3: distance fallback
    if uf.set_count > k_target:
        d_use = micro_features.shape[1] - 4
        D = pairwise_distances(micro_features[:, :d_use])
        iu = np.triu_indices(K_eff, k=1)
        pairs = sorted(zip(iu[0], iu[1], D[iu]), key=lambda t: float(t[2]))
        for i, j, _ in pairs:
            if uf.set_count <= k_target:
                break
            uf.union(int(i), int(j))

    roots = sorted({uf.find(i) for i in range(K_eff)})
    r2m = {r: idx for idx, r in enumerate(roots)}
    return np.array([r2m[uf.find(i)] for i in range(K_eff)], dtype=int)


print("=== TEST 1: Fixed-Rule GOTHIC with kNN connectivity + Stage-2 stop on failed datasets ===")
hard = ["breast_cancer", "ionosphere", "segment", "vehicle", "digits", "wine", "banknote", "olivetti_faces", "pendigits"]
cfg_map = {c[0]: c for c in DATASET_CFGS}
for ds in hard:
    _, k_target, *_ = cfg_map[ds]
    X, y = load_dataset(ds, base_dir=str(REPO_ROOT / "datasets"))
    X, y = X.astype(np.float32), y.astype(int)
    accs_r = []
    for s in [42, 0, 1]:
        set_seed(s)
        X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="random", seed=s)
        pre = FeaturePreprocessor(reduce_dim="auto", pca_trigger_dim=100, pca_dim=128, seed=s)
        X_tr_u = pre.fit_transform_train(X_tr)
        X_te_u = pre.transform_test(X_te)
        n_micro = min(60, max(k_target * 3, int(0.10 * len(X_tr_u))))
        n_micro = min(n_micro, max(k_target + 2, len(X_tr_u) // 3))
        mc = silent_build_mc(X_tr_u, y_tr, n_micro, s)
        edge_list, pair_extra = build_connected_edges(mc["micro_features"], mc["micro_border_indices"], X_tr_u, q=0.35, min_k=4)
        model = PairTransformerNet(
            input_dim=mc["micro_features"].shape[1], d_model=32, n_heads=4, hidden_dim=64, n_layers=2,
            pair_extra_dim=pair_extra.shape[1],
        )
        model = train_scorer(model, mc["micro_features"], mc["micro_major_labels"], edge_list, pair_extra, epochs=1500)
        m2m = merge_two_stage(mc["micro_features"], edge_list, pair_extra, model, k_target, prob_floor=0.5)
        centroids_eff = mc["kmeans"].cluster_centers_[mc["new_to_orig"]]
        preds = m2m[pairwise_distances(X_te_u, centroids_eff).argmin(axis=1)]
        accs_r.append(eval_metrics(y_te, preds))
    print(f"[FIXED+kNN RANDOM 3-seed] {ds:14s} | ACC={np.mean([a['acc'] for a in accs_r]):.3f}±{np.std([a['acc'] for a in accs_r]):.3f} | ARI={np.mean([a['ari'] for a in accs_r]):.3f}")


print("\n=== TEST 2: Coordinate-Free GOTHIC on Open-Set Unseen Classes ===")
for ds, seen_cls, unseen_cls in [
    ("digits", list(range(7)), [7, 8, 9]),
    ("pendigits", list(range(7)), [7, 8, 9]),
    ("segment", [0, 1, 2, 3], [4, 5, 6]),
    ("olivetti_faces", list(range(30)), list(range(30, 40))),
]:
    set_seed(42)
    X, y = load_dataset(ds, base_dir=str(REPO_ROOT / "datasets"))
    X, y = X.astype(np.float32), y.astype(int)
    X_tr_r, y_tr = X[np.isin(y, seen_cls)], y[np.isin(y, seen_cls)]
    X_te_r, y_te = X[np.isin(y, unseen_cls)], y[np.isin(y, unseen_cls)]
    k_un = len(np.unique(y_te))

    pre = FeaturePreprocessor(reduce_dim="auto", pca_trigger_dim=100, pca_dim=128, seed=42)
    X_tr_u = pre.fit_transform_train(X_tr_r)
    X_te_u = pre.transform_test(X_te_r)
    # Normalize per-domain scale using train mean/std
    sc = StandardScaler()
    X_tr_u = sc.fit_transform(X_tr_u).astype(np.float32)
    X_te_u = sc.transform(X_te_u).astype(np.float32)

    mc_tr = silent_build_mc(X_tr_u, y_tr, min(80, len(X_tr_u) // 3), 42)
    e_tr, pe_tr = build_connected_edges(mc_tr["micro_features"], mc_tr["micro_border_indices"], X_tr_u, q=0.35, min_k=4)
    # Strip centroid coordinates -> keep ONLY coordinate-invariant scalar descriptors (last 4 dims) + normalized edge descriptors!
    node_inv_tr = mc_tr["micro_features"][:, -4:].copy()
    pe_inv_tr = pe_tr.copy()
    # Scale edge distances by median distance
    med_tr = float(np.median(pe_inv_tr[:, 0])) + 1e-8
    pe_inv_tr[:, :2] /= med_tr

    model = PairTransformerNet(input_dim=4, d_model=32, n_heads=4, hidden_dim=64, n_layers=2, pair_extra_dim=pe_inv_tr.shape[1])
    model = train_scorer(model, node_inv_tr, mc_tr["micro_major_labels"], e_tr, pe_inv_tr, epochs=1500)

    n_mc_te = min(60, max(k_un * 4, len(X_te_u) // 6))
    mc_te = silent_build_mc(X_te_u, np.zeros(len(X_te_u), dtype=int), n_mc_te, 42)
    e_te, pe_te = build_connected_edges(mc_te["micro_features"], mc_te["micro_border_indices"], X_te_u, q=0.35, min_k=4)
    node_inv_te = mc_te["micro_features"][:, -4:].copy()
    pe_inv_te = pe_te.copy()
    med_te = float(np.median(pe_inv_te[:, 0])) + 1e-8
    pe_inv_te[:, :2] /= med_te

    # Need custom merge passing node_inv_te
    X_nodes = torch.tensor(node_inv_te, dtype=torch.float32)
    pair_idx = torch.tensor(e_te, dtype=torch.long)
    pe_t = torch.tensor(pe_inv_te, dtype=torch.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(X_nodes, pair_idx, pe_t)).numpy()
    uf = UnionFind(len(node_inv_te))
    for idx in np.argsort(-probs):
        if uf.set_count <= k_un:
            break
        i, j = e_te[idx]
        uf.union(int(i), int(j))
    roots = sorted({uf.find(i) for i in range(len(node_inv_te))})
    r2m = {r: idx for idx, r in enumerate(roots)}
    m2m = np.array([r2m[uf.find(i)] for i in range(len(node_inv_te))], dtype=int)
    cents = mc_te["kmeans"].cluster_centers_[mc_te["new_to_orig"]]
    preds = m2m[pairwise_distances(X_te_u, cents).argmin(axis=1)]
    res = eval_metrics(y_te, preds)
    print(f"[COORD-FREE OPEN-SET] {ds:14s} | NMI={res['nmi']:.3f} ARI={res['ari']:.3f} ACC={res['acc']:.3f}")
