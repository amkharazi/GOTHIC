import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python")
RUNNER = str(REPO_ROOT / "runner.py")

DATASETS = {
    "noisy_moons": ("synthetic", 2, dict(n_micro=100, dist_quantile=0.3, b_boundary=5, d_model=32, n_heads=4, attn_hidden=64, n_transformer_layers=2, lr=0.001, weight_decay=0.0001)),
    "seeds": ("real", 3, dict(n_micro=30, dist_quantile=0.3, b_boundary=5, d_model=32, n_heads=4, attn_hidden=64, n_transformer_layers=2, lr=0.001, weight_decay=0.0001)),
    "banknote": ("real", 2, dict(n_micro=25, dist_quantile=0.3, b_boundary=5, d_model=32, n_heads=4, attn_hidden=64, n_transformer_layers=2, lr=0.001, weight_decay=0.0001)),
    "ionosphere": ("real", 2, dict(n_micro=10, dist_quantile=0.9, b_boundary=5, d_model=32, n_heads=4, attn_hidden=64, n_transformer_layers=2, lr=0.001, weight_decay=0.0001)),
    "vehicle": ("real", 4, dict(n_micro=30, dist_quantile=0.4, b_boundary=5, d_model=32, n_heads=4, attn_hidden=64, n_transformer_layers=2, lr=0.001, weight_decay=0.0001)),
    "segment": ("real", 7, dict(n_micro=60, dist_quantile=0.8, b_boundary=5, d_model=32, n_heads=4, attn_hidden=64, n_transformer_layers=2, lr=0.001, weight_decay=0.0001)),
    "pendigits": ("real", 10, dict(n_micro=120, dist_quantile=0.4, b_boundary=5, d_model=32, n_heads=4, attn_hidden=64, n_transformer_layers=4, lr=0.001, weight_decay=0.0001)),
}


def build_commands(dataset: str):
    kind, k_target, g = DATASETS[dataset]
    run_id = f"{dataset}_ID001"
    common = ["--run_id", run_id, "--dataset", dataset, "--seed", "42", "--train_fraction", "0.8", "--split_strategy", "balanced", "--data_root", "datasets"]

    return [
        ("gothic", [
            PYTHON, RUNNER, "--model", "gothic", *common,
            "--n_micro", str(g["n_micro"]), "--kmeans_n_init", "50", "--kmeans_max_iter", "500",
            "--dist_quantile", str(g["dist_quantile"]), "--b_boundary", str(g["b_boundary"]),
            "--d_model", str(g["d_model"]), "--n_heads", str(g["n_heads"]), "--attn_hidden", str(g["attn_hidden"]),
            "--n_transformer_layers", str(g["n_transformer_layers"]), "--train_epochs", "2000",
            "--lr", str(g["lr"]), "--weight_decay", str(g["weight_decay"]),
            "--k_target", str(k_target), "--out_dir", f"outputs/gothic/{kind}",
        ]),
        ("kmeans", [
            PYTHON, RUNNER, "--model", "kmeans", *common,
            "--kmeans_n_init", "50", "--kmeans_max_iter", "500", "--k_target", str(k_target),
            "--out_dir", f"outputs/kmeans/{kind}",
        ]),
        ("dbscan", [
            PYTHON, RUNNER, "--model", "dbscan", *common,
            "--eps", "0.2", "--min_samples", "5", "--out_dir", f"outputs/dbscan/{kind}",
        ]),
        ("hdbscan", [
            PYTHON, RUNNER, "--model", "hdbscan", *common,
            "--min_cluster_size", "5", "--min_samples", "5",
            "--cluster_selection_epsilon", "0.0", "--cluster_selection_method", "eom",
            "--out_dir", f"outputs/hdbscan/{kind}",
        ]),
        ("insdpc", [
            PYTHON, RUNNER, "--model", "insdpc", *common,
            "--k_neighbors", "30", "--k_target", str(k_target), "--out_dir", f"outputs/insdpc/{kind}",
        ]),
        ("amd_dbscan", [
            PYTHON, RUNNER, "--model", "amd_dbscan", *common,
            "--eps", "1.0", "--min_samples", "5", "--k_scale", "15", "--out_dir", f"outputs/amd_dbscan/{kind}",
        ]),
        ("mdbscan", [
            PYTHON, RUNNER, "--model", "mdbscan", *common,
            "--eps_min", "0.05", "--eps_max", "1.0", "--n_levels", "10", "--min_samples", "5",
            "--out_dir", f"outputs/mdbscan/{kind}",
        ]),
        ("spectral", [
            PYTHON, RUNNER, "--model", "spectral", *common,
            "--k_target", str(k_target), "--out_dir", f"outputs/spectral/{kind}",
        ]),
        ("gnn", [
            PYTHON, RUNNER, "--model", "gnn", *common,
            "--k_target", str(k_target), "--knn_k", "10", "--hidden_dim", "64", "--embed_dim", "16",
            "--dropout", "0.1", "--lr", "0.01", "--weight_decay", "0.0001", "--epochs", "200",
            "--kmeans_n_init", "50", "--kmeans_max_iter", "500", "--out_dir", f"outputs/gnn/{kind}",
        ]),
        ("idec", [
            PYTHON, RUNNER, "--model", "idec", *common,
            "--k_target", str(k_target), "--latent_dim", "16", "--hidden_dim", "128",
            "--pretrain_epochs", "100", "--finetune_epochs", "200", "--lr", "0.001",
            "--alpha", "1.0", "--gamma", "1.0", "--update_interval", "10",
            "--out_dir", f"outputs/idec/{kind}",
        ]),
        ("gnn_contrastive", [
            PYTHON, RUNNER, "--model", "gnn_contrastive", *common,
            "--k_target", str(k_target), "--knn_k", "10", "--hidden_dim", "128", "--embed_dim", "64",
            "--dropout", "0.1", "--epochs", "300", "--lr", "0.001", "--weight_decay", "0.0001",
            "--temperature", "0.2", "--edge_drop", "0.2", "--feat_drop", "0.2",
            "--kmeans_n_init", "50", "--kmeans_max_iter", "500",
            "--out_dir", f"outputs/gnn_contrastive/{kind}",
        ]),
    ]


def result_exists(dataset: str, model_name: str, kind: str) -> bool:
    suffix = "" if model_name == "gothic" else f"_{model_name}"
    p = REPO_ROOT / "outputs" / model_name / kind / f"{dataset}_ID001" / f"{dataset}{suffix}_results.txt"
    return p.exists()


def main():
    force_gothic = "--force_gothic" in sys.argv
    targets = [a for a in sys.argv[1:] if a != "--force_gothic"]
    if not targets:
        targets = list(DATASETS.keys())

    for ds in targets:
        kind, _, _ = DATASETS[ds]
        print(f"\n==================== DATASET: {ds} ====================", flush=True)
        for model_name, cmd in build_commands(ds):
            if result_exists(ds, model_name, kind) and not (force_gothic and model_name == "gothic"):
                print(f"[SKIP] {ds} / {model_name} (already exists)", flush=True)
                continue
            t0 = time.time()
            print(f"[RUN] {ds} / {model_name} ...", flush=True)
            try:
                res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=150)
                dt = time.time() - t0
                if res.returncode != 0:
                    print(f"[ERR] {ds} / {model_name} failed in {dt:.1f}s:\n{res.stderr[-800:]}", flush=True)
                else:
                    lines = [ln for ln in res.stdout.splitlines() if "[RESULT]" in ln]
                    print(f"[OK] {ds} / {model_name} ({dt:.1f}s) -> " + " | ".join(lines[-2:]), flush=True)
            except subprocess.TimeoutExpired:
                print(f"[TIMEOUT] {ds} / {model_name} exceeded 150s", flush=True)


if __name__ == "__main__":
    main()
