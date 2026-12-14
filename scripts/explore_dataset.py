"""Study-level label rates, co-occurrence and views; outputs JSON and a figure."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_manifest, study_table
from src.labels import CLASS_NAMES
from src.io_utils import write_json


def main():
    p = argparse.ArgumentParser("官方数据检查级分布分析")
    p.add_argument("--csv", default="data/official/train.csv")
    p.add_argument("--out", default="outputs/eda")
    args = p.parse_args()
    df = load_manifest(args.csv)
    studies = study_table(df)
    y = studies[CLASS_NAMES].to_numpy(np.float32)
    views = df.groupby(["Subject_id", "Study_id"]).size()
    result = {"images": len(df), "studies": len(studies), "patients": df.Subject_id.nunique(),
              "positive_counts": dict(zip(CLASS_NAMES, y.sum(0).astype(int).tolist())),
              "positive_rates": dict(zip(CLASS_NAMES, y.mean(0).tolist())),
              "views_per_study": {str(k): int(v) for k, v in views.value_counts().sort_index().items()},
              "cooccurrence_counts": (y.T @ y).astype(int).tolist()}
    out = Path(args.out)
    write_json(out / "dataset_summary.json", result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(CLASS_NAMES[::-1], y.sum(0)[::-1], color="#326e9d")
    ax.set_xlabel("Positive studies")
    fig.tight_layout()
    fig.savefig(out / "positive_studies.png", dpi=180)
    plt.close(fig)
    print(f"{len(studies)} 次检查 / {len(df)} 张图；分布已保存至 {out}")


if __name__ == "__main__":
    main()
