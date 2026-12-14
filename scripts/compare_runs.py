"""Compare two saved runs without retraining, GPU, or test labels."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.comparison import load_run, paired_patient_bootstrap, file_sha256
from src.data import load_manifest, study_table
from src.labels import CLASS_NAMES
from src.io_utils import write_json


def main(argv=None):
    parser = argparse.ArgumentParser("按检查对齐两组验证预测，并按患者配对bootstrap")
    parser.add_argument("--reference", required=True, help="基准训练输出目录")
    parser.add_argument("--candidate", required=True, help="候选训练输出目录")
    parser.add_argument("--val-csv", default="data/official/val.csv")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs/comparison")
    args = parser.parse_args(argv)
    if args.bootstrap < 0 or not 0 < args.confidence < 1:
        parser.error("bootstrap必须非负，confidence必须位于 (0,1)")
    studies = study_table(load_manifest(args.val_csv))
    ref, first = load_run(args.reference, studies)
    cand, second = load_run(args.candidate, studies)
    bootstrap = paired_patient_bootstrap(studies[CLASS_NAMES].to_numpy(), ref, cand,
                                         studies.Subject_id.to_numpy(), args.bootstrap,
                                         args.confidence, args.seed)
    delta = second["metrics"]["mean_auc"] - first["metrics"]["mean_auc"]
    legacy_defaults = {"spatial_pooling": "avg", "lse_gamma": 1.0,
                       "asl_gamma_pos": 0, "asl_detach_focal_weight": False}
    keys = sorted((set(first["config"]) | set(second["config"]) | set(legacy_defaults))
                  - {"out", "config", "environment", "resume"})
    differences = {}
    for key in keys:
        a, b = (r["config"].get(key, legacy_defaults.get(key)) for r in (first, second))
        if a != b:
            differences[key] = {"reference": a, "candidate": b}
    report = {"studies": len(studies), "patients": studies.Subject_id.nunique(),
              "validation_manifest_sha256": file_sha256(args.val_csv),
              "reference": first, "candidate": second, "delta_macro_auc": delta,
              "config_differences": differences, "bootstrap": bootstrap,
              "interpretation": "Fixed saved predictions on this validation set; interval is exploratory, may condition on defined resamples, and does not account for model selection, repeated tuning, training randomness or domain shift.",
              "performance_scope": "Training/validation totals from history exclude checkpoint I/O and startup; absent measurements remain null."}
    rows = []
    for i, name in enumerate(CLASS_NAMES):
        a, b = (r["metrics"]["per_class_auc"][name] for r in (first, second))
        positives = int(studies[name].sum())
        rows.append({"class": name, "positives": positives, "negatives": len(studies) - positives,
                     "reference_auc": a, "candidate_auc": b,
                     "delta_auc": None if a is None else b - a})
    out = Path(args.out)
    write_json(out / "comparison.json", report)
    pd.DataFrame(rows).to_csv(out / "per_class.csv", index=False, encoding="utf-8")
    print(f"{len(studies)} 次检查 / {report['patients']} 个患者；AUC有效类别 {first['metrics']['auc_defined_classes']}/10；候选减基准 Macro-AUC={delta:+.6f}")
    print(f"bootstrap有效 {bootstrap['valid_replicates']} / 请求 {args.bootstrap}；探索区间 {bootstrap['delta_percentile_interval']}；状态 {bootstrap['status']}")
    print(f"结果: {out}。本比较不自动判定改进成立；解释限制见 comparison.json。")
    return report


if __name__ == "__main__":
    main()
