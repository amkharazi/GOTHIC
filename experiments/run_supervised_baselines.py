import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
    pairwise_distances,
)
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from loader import load_dataset
from helper import set_seed, clustering_accuracy_with_map, UnionFind
from gothic_model import (
    train_test_split_with_strategy,
    build_micro_clusters,
    build_edges_with_pair_features,
)

ALL_DATASETS = [
    ("compound", 6, 91, 0.3, False),
    ("aggregation", 7, 120, 0.3, False),
    ("d31", 31, 85, 0.3, False),
    ("flame", 2, 25, 0.3, False),
    ("jain", 2, 50, 0.3, False),
    ("noisy_circles", 2, 100, 0.3, False),
    ("noisy_moons", 2, 100, 0.3, False),
    ("pathbased", 3, 80, 0.15, False),
    ("r15", 15, 45, 0.3, False),
    ("wine", 3, 5, 0.6, False),
    ("iris", 3, 70, 0.3, False),
    ("breast_cancer", 2, 15, 0.9, False),
    ("digits", 10, 120, 0.4, False),
    ("olivetti_faces", 40, 120, 0.4, True),
    ("seeds", 3, 30, 0.3, False),
    ("banknote", 2, 25, 0.3, False),
    ("ionosphere", 2, 10, 0.9, False),
    ("vehicle", 4, 30, 0.4, False),
    ("segment", 7, 60, 0.8, False),
    ("pendigits", 10, 120, 0.4, False),
]


def eval_metrics(y_true, y_pred):
    nmi = float(normalized_mutual_info_score(y_true, y_pred))
    ami = float(adjusted_mutual_info_score(y_true, y_pred))
    ari = float(adjusted_rand_score(y_true, y_pred))
    fmi = float(fowlkes_mallows_score(y_true, y_pred))
    acc, _ = clustering_accuracy_with_map(y_true, y_pred)
    return dict(nmi=nmi, fmi=fmi, ari=ari, ami=ami, acc=float(acc))


def run_seeded_kmeans(X_tr, y_tr, X_te, k_target, seed=42):
    classes = np.unique(y_tr)
    init_centers = np.vstack([X_tr[y_tr == c].mean(axis=0) for c in classes])
    km = KMeans(n_clusters=len(classes), init=init_centers, n_init=1, max_iter=500, random_state=seed)
    km.fit(X_tr)
    return km.predict(X_te)


def run_nca_kmeans(X_tr, y_tr, X_te, k_target, seed=42):
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_tr)
    Xte_s = scaler.transform(X_te)
    if Xtr_s.shape[1] > 128:
        pca = PCA(n_components=min(128, Xtr_s.shape[0] - 1), random_state=seed)
        Xtr_s = pca.fit_transform(Xtr_s)
        Xte_s = pca.transform(Xte_s)
    n_comp = min(32, Xtr_s.shape[1])
    nca = NeighborhoodComponentsAnalysis(n_components=n_comp, max_iter=200, random_state=seed)
    Xtr_n = nca.fit_transform(Xtr_s, y_tr)
    Xte_n = nca.transform(Xte_s)
    km = KMeans(n_clusters=k_target, n_init=50, max_iter=500, random_state=seed)
    km.fit(Xtr_n)
    return km.predict(Xte_n)


def run_sup_mlp(X_tr, y_tr, X_te, k_target, seed=42):
    set_seed(seed)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_tr).astype(np.float32)
    Xte_s = scaler.transform(X_te).astype(np.float32)
    _, y_idx = np.unique(y_tr, return_inverse=True)

    model = nn.Sequential(
        nn.Linear(Xtr_s.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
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
    return preds


class PairMLPOnly(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 32, hidden_dim: int = 64, pair_extra_dim: int = 5):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        in_dim = 4 * d_model + pair_extra_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, node_features, pair_idx, pair_extra):
        h = self.proj(node_features)
        hi = h[pair_idx[:, 0]]
        hj = h[pair_idx[:, 1]]
        z = torch.cat([hi, hj, torch.abs(hi - hj), hi * hj, pair_extra], dim=1)
        return self.pair_mlp(z).squeeze(1)


def run_sup_pair_mlp(X_tr, y_tr, X_te, k_target, n_micro, q, use_pca, seed=42):
    set_seed(seed)
    if use_pca:
        pca = PCA(n_components=min(128, X_tr.shape[0] - 1, X_tr.shape[1]), random_state=seed)
        Xtr_u = pca.fit_transform(X_tr).astype(np.float32)
        Xte_u = pca.transform(X_te).astype(np.float32)
    else:
        Xtr_u = X_tr.astype(np.float32)
        Xte_u = X_te.astype(np.float32)

    mc = build_micro_clusters(
        X_train_use=Xtr_u,
        y_train=y_tr,
        n_micro=n_micro,
        seed=seed,
        kmeans_n_init=50,
        kmeans_max_iter=500,
        b_boundary=5,
        max_density_dim=64,
    )
    edge_list, _, pair_extra = build_edges_with_pair_features(
        mc["micro_features"], mc["micro_border_indices"], Xtr_u, dist_quantile=q
    )

    X_nodes = torch.tensor(mc["micro_features"], dtype=torch.float32)
    pair_idx = torch.tensor(edge_list, dtype=torch.long)
    extra_t = torch.tensor(pair_extra, dtype=torch.float32)
    y_pairs = torch.tensor(
        (mc["micro_major_labels"][edge_list[:, 0]] == mc["micro_major_labels"][edge_list[:, 1]]).astype(np.float32)
    )

    model = PairMLPOnly(input_dim=mc["micro_features"].shape[1], d_model=32, hidden_dim=64, pair_extra_dim=pair_extra.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_acc, best_loss, best_state = -1.0, float("inf"), None

    model.train()
    for _ in range(2000):
        opt.zero_grad()
        logits = model(X_nodes, pair_idx, extra_t)
        loss = crit(logits, y_pairs)
        loss.backward()
        opt.step()
        with torch.no_grad():
            acc = ((torch.sigmoid(logits) >= 0.5).float() == y_pairs).float().mean().item()
            lv = float(loss.item())
        if (acc > best_acc) or (math.isclose(acc, best_acc) and lv < best_loss):
            best_acc, best_loss = acc, lv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_nodes, pair_idx, extra_t)).numpy()

    K_eff = mc["micro_features"].shape[0]
    uf = UnionFind(K_eff)
    for idx in np.argsort(-probs):
        if uf.set_count <= k_target:
            break
        uf.union(int(edge_list[idx, 0]), int(edge_list[idx, 1]))

    if uf.set_count > k_target:
        centroids = mc["micro_features"][:, :Xtr_u.shape[1]]
        D = pairwise_distances(centroids)
        iu = np.triu_indices(K_eff, k=1)
        for idx in np.argsort(D[iu]):
            if uf.set_count <= k_target:
                break
            uf.union(int(iu[0][idx]), int(iu[1][idx]))

    roots = {}
    micro_to_macro = np.zeros(K_eff, dtype=int)
    for m in range(K_eff):
        r = uf.find(m)
        if r not in roots:
            roots[r] = len(roots)
        micro_to_macro[m] = roots[r]

    centroids_eff = mc["kmeans"].cluster_centers_[mc["new_to_orig"]]
    nearest_te = pairwise_distances(Xte_u, centroids_eff).argmin(axis=1)
    return micro_to_macro[nearest_te]


def main():
    out_path = Path(__file__).resolve().parent / "results" / "supervised_baselines.json"
    all_res = {}
    for ds, k_target, n_micro, q, use_pca in ALL_DATASETS:
        t0 = time.time()
        X, y = load_dataset(ds, base_dir=str(REPO_ROOT / "datasets"))
        X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="balanced", seed=42)

        res_ds = {}
        res_ds["seeded_kmeans"] = eval_metrics(y_te, run_seeded_kmeans(X_tr, y_tr, X_te, k_target))
        res_ds["nca_kmeans"] = eval_metrics(y_te, run_nca_kmeans(X_tr, y_tr, X_te, k_target))
        res_ds["sup_mlp"] = eval_metrics(y_te, run_sup_mlp(X_tr, y_tr, X_te, k_target))
        res_ds["sup_pair_mlp"] = eval_metrics(y_te, run_sup_pair_mlp(X_tr, y_tr, X_te, k_target, n_micro, q, use_pca))

        all_res[ds] = res_ds
        dt = time.time() - t0
        summary = " | ".join(f"{m}: ACC={res_ds[m]['acc']:.2f} ARI={res_ds[m]['ari']:.2f}" for m in res_ds)
        print(f"[{ds:14s}] ({dt:4.1f}s) {summary}", flush=True)

    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
