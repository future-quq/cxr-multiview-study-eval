"""Layer-0: Minimum Detectable Effect (MDE) power analysis for multi-label AUROC.

Answers: Given a validation cohort size and patient clustering, how large must a paired
AUROC difference be to be statistically detectable at significance level ``alpha`` and
statistical power ``power``?

Model:
  - Per-class AUROC SE via Hanley & McNeil (1982) closed-form variance.
  - Patient-clustering inflation via design effect ``design_effect`` (default 1.30).
  - Paired comparison on identical patients with correlation ``rho`` (default 0.85).
  - MDE = (z_{1-alpha/2} + z_{power}) * se_diff.

Usage:
  python -m evaluation.mde --manifest manifest.csv --split patient_split.csv --group C
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from .check_split import DEFAULT_LABELS


def hanley_se(auc: float, n_pos: float, n_neg: float) -> float:
    """Hanley & McNeil (1982) closed-form standard error of AUROC."""
    if n_pos <= 0 or n_neg <= 0:
        raise ValueError("n_pos and n_neg must be positive")
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc * auc / (1.0 + auc)
    num = (
        auc * (1.0 - auc)
        + (n_pos - 1.0) * (q1 - auc * auc)
        + (n_neg - 1.0) * (q2 - auc * auc)
    )
    return math.sqrt(max(num, 0.0) / (n_pos * n_neg))


def norm_ppf(p: float) -> float:
    """Standard normal inverse CDF (Acklam rational approximation, max error < 1.15e-9)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie strictly in (0, 1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)


def compute_mde(
    studies: pd.DataFrame,
    labels=None,
    auc_map=None,
    default_auc: float = 0.80,
    design_effect: float = 1.30,
    rho: float = 0.85,
    alpha: float = 0.05,
    power: float = 0.80,
    group_name: str = "all",
) -> dict:
    labels = list(labels or DEFAULT_LABELS)
    auc_map = dict(auc_map or {})
    n_studies = len(studies)
    if n_studies == 0:
        raise ValueError(f"No studies found for group '{group_name}'")

    z = abs(norm_ppf(alpha / 2.0)) + abs(norm_ppf(1.0 - power))
    rows = []
    for lab in labels:
        n_pos = int(studies[lab].sum())
        n_neg = n_studies - n_pos
        auc = float(auc_map.get(lab, default_auc))
        se = hanley_se(auc, n_pos, n_neg) * design_effect
        se_diff = se * math.sqrt(2.0 * (1.0 - rho))
        mde = z * se_diff
        rows.append({
            "class": lab,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "assumed_auc": round(auc, 4),
            "se_auc": round(se, 4),
            "se_paired_diff": round(se_diff, 4),
            "mde": round(mde, 4),
        })

    table = pd.DataFrame(rows)
    mde_macro_indep = math.sqrt((table["se_paired_diff"] ** 2).sum()) / len(table)
    mde_macro_corr = float(table["se_paired_diff"].mean())
    macro_mde = z * mde_macro_indep

    return {
        "group": group_name,
        "n_studies": n_studies,
        "n_patients": int(studies["Subject_id"].nunique()),
        "design_effect": design_effect,
        "paired_rho": rho,
        "alpha": alpha,
        "power": power,
        "per_class": rows,
        "macro_mde_optimistic": round(macro_mde, 4),
        "macro_mde_conservative": round(z * mde_macro_corr, 4),
        "note": "MDE = minimum AUROC difference resolvable at the specified alpha and power.",
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Compute Hanley-McNeil MDE for multi-label AUROC.")
    ap.add_argument("--manifest", required=True, help="Study/image manifest CSV.")
    ap.add_argument("--split", default=None, help="Optional patient split CSV.")
    ap.add_argument("--group", default="all", help="Split group to analyze (default: all).")
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--auc-json", default=None, help="Optional JSON mapping class -> baseline AUROC.")
    ap.add_argument("--default-auc", type=float, default=0.80)
    ap.add_argument("--design-effect", type=float, default=1.30)
    ap.add_argument("--rho", type=float, default=0.85)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--out", default=None, help="Optional output JSON path.")
    args = ap.parse_args(argv)

    auc_map = json.loads(Path(args.auc_json).read_text(encoding="utf-8")) if args.auc_json else {}
    df = pd.read_csv(args.manifest, dtype={"Subject_id": str, "Study_id": str})
    studies = df.drop_duplicates(["Subject_id", "Study_id"]).copy()

    if args.split:
        split = pd.read_csv(args.split, dtype={"Subject_id": str})
        split.columns = [c.strip().lower() for c in split.columns]
        subj2group = dict(zip(split["subject_id"], split["group"]))
        studies["group"] = studies["Subject_id"].map(subj2group)
        if args.group != "all":
            studies = studies[studies["group"] == args.group]

    result = compute_mde(
        studies,
        labels=args.labels,
        auc_map=auc_map,
        default_auc=args.default_auc,
        design_effect=args.design_effect,
        rho=args.rho,
        alpha=args.alpha,
        power=args.power,
        group_name=args.group,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== Group {result['group']}: {result['n_studies']} studies / {result['n_patients']} patients ===")
    print(pd.DataFrame(result["per_class"]).to_string(index=False))
    print(
        f"\nMacro-AUROC MDE: optimistic={result['macro_mde_optimistic']:.4f} "
        f"/ conservative={result['macro_mde_conservative']:.4f}"
    )


if __name__ == "__main__":
    main()
