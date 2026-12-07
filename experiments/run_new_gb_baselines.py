import contextlib
import io
import json
import os
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import types
for _pkg in ("pandas", "seaborn"):
    if _pkg not in sys.modules:
        try:
            __import__(_pkg)
        except ImportError:
            _stub = types.ModuleType(_pkg)
            _stub.DataFrame = type("DataFrame", (), {})
            _stub.Series = type("Series", (), {})
            _stub.set = lambda *a, **kw: None
            _stub.color_palette = lambda *a, **kw: []
            sys.modules[_pkg] = _stub

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import SpectralClustering, k_means
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_DIR = Path(__file__).resolve().parent / "results"
NB_DIR = Path(__file__).resolve().parent / "external_baselines"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(NB_DIR / "GBC"))
sys.path.insert(0, str(NB_DIR / "GBSC"))

from loader import load_dataset
from helper import set_seed, clustering_accuracy_with_map
from gothic_model import train_test_split_with_strategy

DATASETS = [
    ("compound", 6), ("aggregation", 7), ("d31", 31), ("flame", 2),
    ("jain", 2), ("noisy_circles", 2), ("pathbased", 3), ("r15", 15), ("noisy_moons", 2),
    ("wine", 3), ("iris", 3), ("breast_cancer", 2), ("digits", 10), ("olivetti_faces", 40),
    ("seeds", 3), ("banknote", 2), ("ionosphere", 2), ("vehicle", 4), ("segment", 7), ("pendigits", 10),
]


def eval_metrics(y_true, y_pred):
    nmi = float(normalized_mutual_info_score(y_true, y_pred))
    ami = float(adjusted_mutual_info_score(y_true, y_pred))
    ari = float(adjusted_rand_score(y_true, y_pred))
    fmi = float(fowlkes_mallows_score(y_true, y_pred))
    acc, _ = clustering_accuracy_with_map(y_true, y_pred)
    return dict(nmi=nmi, fmi=fmi, ari=ari, ami=ami, acc=float(acc))


def predict_1nn(X_tr, y_tr_pred, X_te):
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(X_tr)
    _, idx = nn.kneighbors(X_te)
    return np.asarray(y_tr_pred, dtype=int)[idx.squeeze(1)]


# ---------------------------------------------------------
# 1. GBC (wylbdthxbw/GBC): Granular-Ball Hierarchical Clustering
# ---------------------------------------------------------
def run_gbc(X_tr, X_te, k_target):
    from ball_divide_cluster_final import divide_ball_GBC_y
    with contextlib.redirect_stdout(io.StringIO()):
        y_tr_pred = divide_ball_GBC_y(X_tr.astype(np.float64), k_target, False)
    y_tr_pred = np.asarray(y_tr_pred, dtype=int)
    scaler = MinMaxScaler()
    Xtr_s = scaler.fit_transform(X_tr)
    Xte_s = scaler.transform(X_te)
    return predict_1nn(Xtr_s, y_tr_pred, Xte_s)


# ---------------------------------------------------------
# 2. GBSC (xjnine/GBSC): Granular-Ball Spectral Clustering
# ---------------------------------------------------------
def run_gbsc(X_tr, X_te, k_target):
    import GranularBallUCI as gbu
    scaler = MinMaxScaler(feature_range=(0, 1))
    data = scaler.fit_transform(X_tr.astype(np.float64))
    Xte_s = scaler.transform(X_te.astype(np.float64))

    gb_list_temp = [data]
    while True:
        old_n = len(gb_list_temp)
        gb_list_temp = gbu.division_2_2(gb_list_temp, len(data))
        if len(gb_list_temp) == old_n:
            break

    radii = [gbu.get_radius(gb) for gb in gb_list_temp if len(gb) >= 2]
    if radii:
        r_det = max(float(np.median(radii)), float(np.mean(radii)))
        while True:
            old_n = len(gb_list_temp)
            gb_list_temp = gbu.normalized_ball(gb_list_temp, r_det)
            if len(gb_list_temp) == old_n:
                break

    gb_list_temp = [gb for gb in gb_list_temp if len(gb) > 0]
    if len(gb_list_temp) <= k_target:
        # Fallback if very few balls created on tiny dataset
        sc = SpectralClustering(n_clusters=k_target, assign_labels="discretize", random_state=42)
        y_tr_pred = sc.fit_predict(data)
        return predict_1nn(data, y_tr_pred, Xte_s)

    centers = np.array([gb.mean(axis=0) for gb in gb_list_temp])
    ball_radii = np.array([max(((gb - c) ** 2).sum(axis=1) ** 0.5) if len(gb) > 1 else 0.0 for gb, c in zip(gb_list_temp, centers)])

    n_gb = len(gb_list_temp)
    deta = 2.0 * (0.1 ** 2)
    C_dist = squareform(pdist(centers))
    affinity = np.zeros((n_gb, n_gb), dtype=np.float64)
    for i in range(n_gb):
        for j in range(n_gb):
            if i == j:
                continue
            val = -(C_dist[i, j] - ball_radii[i] - ball_radii[j])
            val = np.clip(val / deta, -500.0, 50.0)
            affinity[i, j] = np.exp(val)

    clustering = SpectralClustering(n_clusters=k_target, affinity="precomputed", assign_labels="discretize", random_state=42)
    ball_labels = clustering.fit_predict(affinity)
    # Assign each point to its containing ball (or nearest center)
    nn_ball = NearestNeighbors(n_neighbors=1).fit(centers)
    _, te_ball_idx = nn_ball.kneighbors(Xte_s)
    return ball_labels[te_ball_idx.squeeze(1)]


# ---------------------------------------------------------
# 3. GB-DP (DongdongCheng/GB-DP, IEEE TNNLS 2023)
# ---------------------------------------------------------
def run_gbdp(X_tr, X_te, k_target):
    import importlib.util
    spec = importlib.util.spec_from_file_location("gbdp_mod", str(NB_DIR / "GB-DP" / "GB-DP.py"))
    gbdp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gbdp)

    data = X_tr.astype(np.float64)
    num = int(np.ceil(np.sqrt(data.shape[0])))
    gb_list = [data]
    while True:
        b1 = len(gb_list)
        gb_list = gbdp.splits(gb_list, num=num, splitting_method="2-means")
        gb_list = [g for g in gb_list if len(g) > 0]
        if len(gb_list) == b1:
            break

    centers, radii, qualities, mean_rs = [], [], [], []
    for gb in gb_list:
        c, r = gbdp.calculate_center_and_radius(gb)
        q_val, mr = gbdp.get_ball_quality(gb, c)
        centers.append(c)
        radii.append(r)
        qualities.append(q_val)
        mean_rs.append(mr)
    centersA = np.array(centers)
    radiusA = np.array(radii)
    qualA = np.array(qualities)

    # Guard division by zero when mean_r == 0
    ball_dens = np.zeros(len(gb_list), dtype=np.float64)
    for i in range(len(gb_list)):
        if radiusA[i] > 0 and mean_rs[i] > 0:
            ball_dens[i] = qualA[i] / (radiusA[i] * radiusA[i] * mean_rs[i])

    ball_dist = gbdp.ball_distance(centersA)
    ball_min_d, ball_nearest = gbdp.ball_min_dist(ball_dist, ball_dens)

    # Standard DPC automated top-k_target peak selection via gamma = rho * delta
    gamma = ball_dens * ball_min_d
    k_pick = min(k_target, len(gb_list))
    ball_centers = np.argsort(-gamma)[:k_pick]
    ball_labs = gbdp.ball_cluster(ball_dens, ball_centers, ball_nearest, ball_min_d)
    ball_labs = np.asarray(ball_labs, dtype=int)

    nn_ball = NearestNeighbors(n_neighbors=1).fit(centersA)
    _, te_idx = nn_ball.kneighbors(X_te.astype(np.float64))
    return ball_labs[te_idx.squeeze(1)]


# ---------------------------------------------------------
# 4. SAGBC (Du-Team/SAGBC, Info. Sciences 2026) - Pure Python MSF
# ---------------------------------------------------------
def run_sagbc(X_tr, X_te, k_target):
    import importlib.util
    spec = importlib.util.spec_from_file_location("sagbc_edge", str(NB_DIR / "SAGBC" / "SAGBC" / "edge.py"))
    edge_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(edge_mod)
    Edge = edge_mod.Edge

    fea = X_tr.astype(np.float64)
    n = fea.shape[0]
    k_init = min(n, max(30, n // 2))

    def split_ball(d):
        D = squareform(pdist(d))
        r1, c1 = np.unravel_index(np.argmax(D), D.shape)
        d1 = np.linalg.norm(d - d[r1], axis=1)
        d2 = np.linalg.norm(d - d[c1], axis=1)
        mask = d1 < d2
        if mask.all() or (~mask).all():
            half = len(d) // 2
            return d[:half], d[half:]
        return d[mask], d[~mask]

    rng = np.random.RandomState(42)
    cell = [fea[rng.choice(n, k_init, replace=False)]]
    while True:
        old = len(cell)
        new_cell = []
        for b in cell:
            if len(b) > 8:
                b1, b2 = split_ball(b)
                new_cell.extend([b1, b2])
            else:
                new_cell.append(b)
        cell = new_cell
        if len(cell) == old:
            break

    anchors = np.vstack([b[0] if len(b) == 1 else b.mean(axis=0) for b in cell])
    K = min(5, len(anchors))
    nn = NearestNeighbors(n_neighbors=K).fit(anchors)
    knnDist, knnIdx = nn.kneighbors(fea)
    mean_d = max(float(np.mean(knnDist)), 1e-8)
    Gsdx = np.exp(-(knnDist ** 2) / (2 * mean_d ** 2))
    Gsdx[Gsdx == 0] = np.finfo(float).eps

    anchor_to_pts = defaultdict(list)
    for pid in range(n):
        for aid in knnIdx[pid]:
            anchor_to_pts[int(aid)].append(pid)

    radii = np.zeros(len(anchors))
    for idx, anc in enumerate(anchors):
        pts = anchor_to_pts.get(idx, [])
        if pts:
            dists = np.linalg.norm(fea[pts] - anc, axis=1)
            ws = []
            for pid in pts:
                loc = np.where(knnIdx[pid] == idx)[0]
                ws.append(Gsdx[pid][loc[0]] if len(loc) else 0.0)
            w_arr = np.array(ws)
            radii[idx] = np.average(dists, weights=w_arr) if w_arr.sum() > 0 else np.mean(dists)

    tree = KDTree(anchors)
    edges = []
    for cid in range(len(anchors)):
        nbrs = tree.query_ball_point(anchors[cid], r=max(radii[cid] * 2.0, 1e-8))
        pts_c = set(anchor_to_pts.get(cid, []))
        if not pts_c:
            continue
        for nid in nbrs:
            if nid <= cid:
                continue
            pts_n = set(anchor_to_pts.get(nid, []))
            if not pts_n:
                continue
            shared = len(pts_c & pts_n)
            if shared == 0:
                continue
            sim_w = shared / min(len(pts_c), len(pts_n))
            edges.append(Edge(cid, nid, weight=1.0 - sim_w))

    # Minimum Spanning Forest (Union-Find over anchors with edges; singleton fallback for unlinked anchors)
    parent = list(range(len(anchors)))
    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    def union(u, v):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv

    for e in sorted(edges, key=lambda x: x.weight):
        union(e.u, e.v)

    roots = sorted({find(i) for i in range(len(anchors))})
    rmap = {r: idx for idx, r in enumerate(roots)}
    anc_labels = np.array([rmap[find(i)] for i in range(len(anchors))], dtype=int)

    # Assign train points to best weighted anchor, then test points via 1-NN
    tr_pred = np.zeros(n, dtype=int)
    for pid in range(n):
        best_pos = int(np.argmax(Gsdx[pid]))
        tr_pred[pid] = anc_labels[int(knnIdx[pid, best_pos])]
    return predict_1nn(fea, tr_pred, X_te.astype(np.float64))


def main():
    methods = [
        ("gbc", run_gbc),
        ("gbsc", run_gbsc),
        ("gb_dp", run_gbdp),
        ("sagbc", run_sagbc),
    ]
    out = {}
    for ds, k_target in DATASETS:
        set_seed(42)
        X, y = load_dataset(ds, base_dir=str(REPO_ROOT / "datasets"))
        X, y = X.astype(np.float32), y.astype(int)
        X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="balanced", seed=42)

        out[ds] = {}
        line = [f"{ds:14s}"]
        for mname, fn in methods:
            set_seed(42)
            t0 = time.perf_counter()
            try:
                preds = fn(X_tr, X_te, k_target)
                dt = time.perf_counter() - t0
                met = eval_metrics(y_te, preds)
                met["time_s"] = round(dt, 3)
                out[ds][mname] = met
                line.append(f"{mname}: NMI={met['nmi']:.2f} ARI={met['ari']:.2f} ACC={met['acc']:.2f} ({dt:.1f}s)")
            except Exception as e:
                out[ds][mname] = {"error": str(e)}
                line.append(f"{mname}: ERR({e})")
        print(" | ".join(line), flush=True)

    print("\n=== 20-DATASET AVERAGES ===")
    for mname, _ in methods:
        valid = [out[ds][mname] for ds, _ in DATASETS if "acc" in out[ds].get(mname, {})]
        print(
            f"{mname:8s} ({len(valid)}/20 ok): "
            f"NMI={np.mean([v['nmi'] for v in valid]):.4f} | "
            f"ARI={np.mean([v['ari'] for v in valid]):.4f} | "
            f"ACC={np.mean([v['acc'] for v in valid]):.4f}"
        )

    out_path = SCRATCH_DIR / "new_gb_baselines.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
