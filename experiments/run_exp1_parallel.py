import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_DIR = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRATCH_DIR))

from loader import load_dataset
from gothic_model import train_test_split_with_strategy
from run_3_diagnostics import DATASET_CFGS, run_gothic_core, run_kmeans, run_sup_mlp


def eval_one_dataset(args):
    strategy, cfg, seeds = args
    torch.set_num_threads(1)
    name, k_target, n_micro, q, b_bnd, d_model, n_heads, attn_hid, n_layers, lr, wd, red_dim, pca_dim = cfg
    X, y = load_dataset(name, base_dir=str(REPO_ROOT / "datasets"))
    X = X.astype(np.float32)
    y = y.astype(int)

    res_ds = {"gothic": [], "kmeans": [], "sup_mlp": []}
    for s in seeds:
        X_tr, X_te, y_tr, y_te, _, _ = train_test_split_with_strategy(X, y, train_frac=0.8, strategy=strategy, seed=s)
        res_ds["gothic"].append(
            run_gothic_core(
                X_tr, y_tr, X_te, y_te,
                k_target, min(n_micro, len(X_tr)), q, b_bnd, d_model, n_heads, attn_hid, n_layers, lr, wd,
                reduce_dim=red_dim, pca_dim=pca_dim, seed=s, epochs=2000, use_transformer=True
            )
        )
        res_ds["kmeans"].append(run_kmeans(X_tr, y_tr, X_te, y_te, k_target, seed=s))
        res_ds["sup_mlp"].append(run_sup_mlp(X_tr, y_tr, X_te, y_te, k_target, seed=s))

    summary = {
        meth: {
            m: {"mean": float(np.mean([r[m] for r in runs])), "std": float(np.std([r[m] for r in runs]))}
            for m in ["nmi", "ari", "acc"]
        }
        for meth, runs in res_ds.items()
    }
    return strategy, name, summary


def main():
    tasks = []
    for cfg in DATASET_CFGS:
        tasks.append(("random", cfg, [42, 0, 1, 2, 3]))
        tasks.append(("balanced", cfg, [42, 0, 1]))

    out = {"random": {}, "balanced": {}}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(eval_one_dataset, t) for t in tasks]
        for fut in as_completed(futs):
            strategy, name, summary = fut.result()
            out[strategy][name] = summary
            g, km, sm = summary["gothic"], summary["kmeans"], summary["sup_mlp"]
            print(
                f"[{strategy.upper():8s}] {name:14s} | "
                f"GOTHIC ACC={g['acc']['mean']:.3f}±{g['acc']['std']:.3f} ARI={g['ari']['mean']:.3f}±{g['ari']['std']:.3f} | "
                f"KMeans ACC={km['acc']['mean']:.3f}±{km['acc']['std']:.3f} | "
                f"SupMLP ACC={sm['acc']['mean']:.3f}±{sm['acc']['std']:.3f}",
                flush=True,
            )

    out_path = SCRATCH_DIR / "diag_exp1_parallel.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
