import concurrent.futures
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python")
GOTHIC_PY = str(REPO_ROOT / "gothic_model.py")
TUNE_OUT = Path(__file__).resolve().parent / "results" / "outputs_fast_tune"

GRIDS = {
    "banknote": (2, [
        (n, q, l)
        for n in [10, 25, 50, 80]
        for q in [0.3, 0.5, 0.7, 0.9]
        for l in [2]
    ]),
    "ionosphere": (2, [
        (n, q, l)
        for n in [10, 20, 40, 70]
        for q in [0.3, 0.5, 0.7, 0.9]
        for l in [2]
    ]),
    "segment": (7, [
        (n, q, l)
        for n in [15, 30, 60, 100]
        for q in [0.4, 0.6, 0.8, 0.9]
        for l in [2, 3]
    ]),
    "vehicle": (4, [
        (n, q, l)
        for n in [15, 30, 60, 100]
        for q in [0.4, 0.6, 0.8, 0.9]
        for l in [2]
    ]),
}

RE_FLOAT = r"[-+]?\d*\.\d+|\d+|nan"


def parse_results(txt_path: Path):
    s = txt_path.read_text(encoding="utf-8", errors="ignore")
    out = {}
    for key, label in [
        ("train_nmi", "Train NMI"),
        ("train_acc", "Train ACC"),
        ("test_nmi", "Test NMI"),
        ("test_ami", "Test AMI"),
        ("test_ari", "Test ARI"),
        ("test_fmi", "Test FMI"),
        ("test_acc", "Test ACC"),
    ]:
        m = re.search(rf"{label}\s*=\s*({RE_FLOAT})", s)
        if m:
            out[key] = float(m.group(1))
    return out


def run_trial(args):
    ds, k_target, n_micro, q, layers = args
    run_id = f"{ds}_m{n_micro}_q{str(q).replace('.', 'p')}_L{layers}"
    out_dir = TUNE_OUT / ds
    cmd = [
        PYTHON, GOTHIC_PY,
        "--dataset", ds,
        "--run_id", run_id,
        "--seed", "42",
        "--train_fraction", "0.8",
        "--split_strategy", "balanced",
        "--n_micro", str(n_micro),
        "--kmeans_n_init", "50",
        "--kmeans_max_iter", "500",
        "--dist_quantile", str(q),
        "--b_boundary", "5",
        "--d_model", "32",
        "--n_heads", "4",
        "--attn_hidden", "64",
        "--n_transformer_layers", str(layers),
        "--train_epochs", "2000",
        "--lr", "0.001",
        "--weight_decay", "0.0001",
        "--k_target", str(k_target),
        "--data_root", "datasets",
        "--out_dir", str(out_dir),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    dt = time.time() - t0
    if res.returncode != 0:
        return (ds, n_micro, q, layers, dt, None)
    txt = out_dir / run_id / f"{ds}_results.txt"
    return (ds, n_micro, q, layers, dt, parse_results(txt))


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(GRIDS.keys())
    tasks = []
    for ds in targets:
        k_target, combos = GRIDS[ds]
        for n_micro, q, layers in combos:
            tasks.append((ds, k_target, n_micro, q, layers))

    print(f"Launching {len(tasks)} trials across {targets} with 4 workers ...", flush=True)
    results_by_ds = {ds: [] for ds in targets}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_trial, tasks):
            ds, n_micro, q, layers, dt, metrics = res
            if metrics is None:
                print(f"[FAIL] {ds} n={n_micro} q={q} L={layers} ({dt:.1f}s)", flush=True)
            else:
                results_by_ds[ds].append((metrics.get("test_acc", -1), metrics.get("test_nmi", -1), n_micro, q, layers, metrics))
                print(
                    f"[OK] {ds} n={n_micro:3d} q={q} L={layers} ({dt:.1f}s) -> "
                    f"NMI={metrics.get('test_nmi', 0):.4f} ARI={metrics.get('test_ari', 0):.4f} ACC={metrics.get('test_acc', 0):.4f} "
                    f"(Train NMI={metrics.get('train_nmi', 0):.4f})",
                    flush=True,
                )

    print("\n=== BEST CONFIGS PER DATASET ===", flush=True)
    for ds in targets:
        rows = sorted(results_by_ds[ds], key=lambda x: (x[1], x[0]), reverse=True)
        for rank, (_, _, n_micro, q, layers, m) in enumerate(rows[:3], 1):
            print(f"{ds} #{rank}: n_micro={n_micro}, q={q}, L={layers} -> NMI={m['test_nmi']:.4f}, AMI={m['test_ami']:.4f}, ARI={m['test_ari']:.4f}, FMI={m['test_fmi']:.4f}, ACC={m['test_acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
