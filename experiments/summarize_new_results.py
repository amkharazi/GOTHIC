import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

NEW_DATASETS = [
    ("noisy_moons", "synthetic"),
    ("seeds", "real"),
    ("banknote", "real"),
    ("ionosphere", "real"),
    ("vehicle", "real"),
    ("segment", "real"),
    ("pendigits", "real"),
]

MODELS = [
    "gothic",
    "kmeans",
    "spectral",
    "dbscan",
    "hdbscan",
    "insdpc",
    "amd_dbscan",
    "mdbscan",
    "gnn",
    "idec",
    "gnn_contrastive",
]

RE_FLOAT = r"([-+]?\d*\.\d+|\d+|nan)"


def parse_txt(path: Path):
    if not path.exists():
        return None
    s = path.read_text(encoding="utf-8", errors="ignore")
    out = {}
    patterns = {
        "nmi": r"Test NMI\s*=\s*" + RE_FLOAT,
        "ami": r"Test AMI\s*=\s*" + RE_FLOAT,
        "ari": r"Test ARI\s*=\s*" + RE_FLOAT,
        "fmi": r"Test FMI\s*=\s*" + RE_FLOAT,
        "acc": r"Test ACC\s*=\s*" + RE_FLOAT,
        "sil": r"Test Silhouette(?:\(Z\))?\s*=\s*" + RE_FLOAT,
        "db": r"Test DB(?:\(Z\))?\s*=\s*" + RE_FLOAT,
        "ch": r"Test CH(?:\(Z\))?\s*=\s*" + RE_FLOAT,
    }
    for k, pat in patterns.items():
        m = re.search(pat, s)
        out[k] = float(m.group(1)) if m else float("nan")
    return out


def fmt(v):
    if v != v:  # nan
        return "nan"
    return f"{v:.2f}"


def fmt3(v):
    if v != v:
        return "nan"
    return f"{v:.3f}"


def main():
    for ds, kind in NEW_DATASETS:
        print(f"\n### Dataset: {ds} ({kind})")
        print("| Model | NMI | FMI | ARI | AMI | ACC | Sil | DB | CH |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in MODELS:
            suffix = "" if m == "gothic" else f"_{m}"
            p = REPO_ROOT / "outputs" / m / kind / f"{ds}_ID001" / f"{ds}{suffix}_results.txt"
            res = parse_txt(p)
            if res is None:
                print(f"| {m} | TIMEOUT/N/A | - | - | - | - | - | - | - |")
            else:
                print(
                    f"| {m} | {res['nmi']:.4f} | {res['fmi']:.4f} | {res['ari']:.4f} | "
                    f"{res['ami']:.4f} | {res['acc']:.4f} | {fmt3(res['sil'])} | {fmt3(res['db'])} | {fmt(res['ch'])} |"
                )


if __name__ == "__main__":
    main()
