import sys
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    adjusted_rand_score,
    fowlkes_mallows_score,
    pairwise_distances,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from loader import load_dataset
from helper import set_seed, majority_label, clustering_accuracy_with_map
from gothic_model import (
    train_test_split_with_strategy,
    build_micro_clusters,
    build_edges_with_pair_features,
    PairTransformerNet,
    merge_micro_clusters_learned,
)

CONFIGS = {
    "compound": (6, 91, 0.3, 2),
    "jain": (2, 50, 0.3, 2),
    "noisy_moons": (2, 100, 0.3, 2),
    "banknote": (2, 25, 0.3, 2),
    "digits": (10, 120, 0.4, 4),
    "pendigits": (10, 120, 0.4, 4),
}


def run_label_fraction(ds: str, frac: float, seed: int = 42):
    set_seed(seed)
    k_target, n_micro, q, n_layers = CONFIGS[ds]
    X, y = load_dataset(ds, base_dir=str(REPO_ROOT / "datasets"))
    X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy="balanced", seed=seed)

    mc = build_micro_clusters(
        X_train_use=X_tr.astype(np.float32),
        y_train=y_tr,
        n_micro=n_micro,
        seed=seed,
        kmeans_n_init=50,
        kmeans_max_iter=500,
        b_boundary=5,
        max_density_dim=64,
    )
    edge_list, _, pair_extra = build_edges_with_pair_features(
        mc["micro_features"], mc["micro_border_indices"], X_tr.astype(np.float32), dist_quantile=q
    )

    # Reveal labels for only `frac` of training samples (stratified per class)
    rng = np.random.RandomState(seed)
    labeled_mask = np.zeros(len(y_tr), dtype=bool)
    if frac >= 1.0:
        labeled_mask[:] = True
    else:
        for c in np.unique(y_tr):
            idx_c = np.where(y_tr == c)[0]
            n_keep = max(1, int(round(frac * len(idx_c))))
            chosen = rng.choice(idx_c, size=min(n_keep, len(idx_c)), replace=False)
            labeled_mask[chosen] = True

    micro_labels = []
    for idx_m in mc["micro_member_indices"]:
        lab_idx = idx_m[labeled_mask[idx_m]]
        if len(lab_idx) == 0:
            micro_labels.append(-1)
        else:
            micro_labels.append(int(majority_label(y_tr[lab_idx])))
    micro_labels = np.array(micro_labels, dtype=int)

    valid_edges = (micro_labels[edge_list[:, 0]] >= 0) & (micro_labels[edge_list[:, 1]] >= 0)
    sup_edges = edge_list[valid_edges]
    sup_extra = pair_extra[valid_edges] if pair_extra.size else pair_extra
    sup_y = (micro_labels[sup_edges[:, 0]] == micro_labels[sup_edges[:, 1]]).astype(np.float32)

    device = torch.device("cpu")
    X_nodes = torch.tensor(mc["micro_features"], dtype=torch.float32, device=device)
    pair_idx_sup = torch.tensor(sup_edges, dtype=torch.long, device=device)
    extra_sup = torch.tensor(sup_extra, dtype=torch.float32, device=device) if sup_extra.size else None
    y_pairs = torch.tensor(sup_y, dtype=torch.float32, device=device)

    model = PairTransformerNet(
        input_dim=mc["micro_features"].shape[1],
        d_model=32,
        n_heads=4,
        hidden_dim=64,
        n_layers=n_layers,
        pair_extra_dim=pair_extra.shape[1] if pair_extra.size else 0,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_acc, best_loss, best_state = -1.0, float("inf"), None

    model.train()
    for _ in range(2000):
        opt.zero_grad()
        logits = model(X_nodes, pair_idx_sup, extra_sup)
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
    micro_to_macro = merge_micro_clusters_learned(
        mc["micro_features"], edge_list, pair_extra, model, device, k_target=k_target
    )
    centroids_eff = mc["kmeans"].cluster_centers_[mc["new_to_orig"]]
    nearest_te = pairwise_distances(X_te.astype(np.float32), centroids_eff).argmin(axis=1)
    y_pred_te = micro_to_macro[nearest_te]

    nmi = normalized_mutual_info_score(y_te, y_pred_te)
    ari = adjusted_rand_score(y_te, y_pred_te)
    acc_te, _ = clustering_accuracy_with_map(y_te, y_pred_te)
    n_labeled_micro = int((micro_labels >= 0).sum())
    return nmi, ari, acc_te, n_labeled_micro, len(micro_labels), len(sup_edges), len(edge_list)


def main():
    for ds in ["compound", "jain", "noisy_moons", "banknote", "digits", "pendigits"]:
        print(f"\n=== Label-Budget Sweep: {ds} ===", flush=True)
        for frac in [0.10, 0.25, 0.50, 1.00]:
            nmi, ari, acc, nm_lab, nm_tot, ne_sup, ne_tot = run_label_fraction(ds, frac)
            print(
                f"frac={frac:4.2f} | labeled_micro={nm_lab:3d}/{nm_tot:3d} "
                f"sup_edges={ne_sup:4d}/{ne_tot:4d} | Test NMI={nmi:.4f} ARI={ari:.4f} ACC={acc:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
