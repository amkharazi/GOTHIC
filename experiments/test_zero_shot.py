import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, adjusted_mutual_info_score, fowlkes_mallows_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from loader import load_dataset
from helper import set_seed, clustering_accuracy_with_map
from gothic_model import (
    train_test_split_with_strategy,
    build_micro_clusters,
    build_edges_with_pair_features,
    PairTransformerNet,
    merge_micro_clusters_learned,
)
from sklearn.metrics import pairwise_distances

SYNTH_CFG = {
    "compound": (6, 91, 0.3, 2, 32, 4, 64),
    "aggregation": (7, 120, 0.3, 2, 32, 4, 64),
    "d31": (31, 85, 0.3, 2, 32, 4, 64),
    "flame": (2, 25, 0.3, 2, 32, 4, 64),
    "jain": (2, 50, 0.3, 2, 32, 4, 64),
    "noisy_circles": (2, 100, 0.3, 2, 32, 4, 64),
    "noisy_moons": (2, 100, 0.3, 2, 32, 4, 64),
    "r15": (15, 45, 0.3, 2, 32, 4, 64),
}


def eval_zero_shot(src_ds: str, tgt_ds: str):
    set_seed(42)
    _, _, _, n_layers, d_model, n_heads, hidden = SYNTH_CFG[src_ds]
    ckpt = REPO_ROOT / "outputs" / "gothic" / "synthetic" / f"{src_ds}_ID001" / "checkpoints" / f"gothic_pair_transformer_best_{src_ds}.pt"

    k_target, n_micro, q, _, _, _, _ = SYNTH_CFG[tgt_ds]
    X, y = load_dataset(tgt_ds, base_dir=str(REPO_ROOT / "datasets"))
    X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="balanced", seed=42)

    mc = build_micro_clusters(
        X_train_use=X_tr.astype(np.float32),
        y_train=y_tr,
        n_micro=n_micro,
        seed=42,
        kmeans_n_init=50,
        kmeans_max_iter=500,
        b_boundary=5,
        max_density_dim=64,
    )
    edge_list, _, pair_extra = build_edges_with_pair_features(
        mc["micro_features"], mc["micro_border_indices"], X_tr.astype(np.float32), dist_quantile=q
    )

    model = PairTransformerNet(
        input_dim=mc["micro_features"].shape[1],
        d_model=d_model,
        n_heads=n_heads,
        hidden_dim=hidden,
        n_layers=n_layers,
        pair_extra_dim=pair_extra.shape[1] if pair_extra.size else 0,
    )
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()

    micro_to_macro = merge_micro_clusters_learned(
        mc["micro_features"], edge_list, pair_extra, model, torch.device("cpu"), k_target=k_target
    )

    centroids_eff = mc["kmeans"].cluster_centers_[mc["new_to_orig"]]
    nearest_te = pairwise_distances(X_te.astype(np.float32), centroids_eff).argmin(axis=1)
    y_pred_te = micro_to_macro[nearest_te]

    nmi = normalized_mutual_info_score(y_te, y_pred_te)
    ari = adjusted_rand_score(y_te, y_pred_te)
    acc, _ = clustering_accuracy_with_map(y_te, y_pred_te)
    return nmi, ari, acc


def main():
    pairs = [
        ("aggregation", "compound"),
        ("aggregation", "flame"),
        ("aggregation", "jain"),
        ("compound", "aggregation"),
        ("compound", "flame"),
        ("compound", "jain"),
        ("noisy_circles", "noisy_moons"),
        ("noisy_moons", "noisy_circles"),
        ("flame", "jain"),
        ("jain", "flame"),
    ]
    for src, tgt in pairs:
        nmi, ari, acc = eval_zero_shot(src, tgt)
        print(f"[ZERO-SHOT] {src:14s} -> {tgt:14s} | NMI={nmi:.4f} ARI={ari:.4f} ACC={acc:.4f}")


if __name__ == "__main__":
    main()
