"""Layer-0: Patient-clustered paired bootstrap evaluator with pre-registered MDE verdicts.

Evaluates study-level multi-label predictions with:
  - Per-class & Macro AUROC with patient-clustered 95% bootstrap confidence intervals
  - Paired candidate-vs-control difference intervals on identical patient resamples
  - Single-view vs multi-view stratification (when multi-view counts are available)
  - Pre-registered MDE verdict: ``adopt``, ``weak_positive``, ``no_evidence``, or ``reject``

Usage:
  python -m evaluation.evaluate --manifest manifest.csv --split split.csv --group C --pred cand.csv --control ctrl.csv
  python -m evaluation.evaluate --truth-inline --pred cand_with_labels.csv --control ctrl.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .check_split import DEFAULT_LABELS


def load_truth(manifest_path: Path, split_path: Path = None, group: str = "all", labels=None) -> pd.DataFrame:
    labels = list(labels or DEFAULT_LABELS)
    df = pd.read_csv(manifest_path, dtype={"Subject_id": str, "Study_id": str})
    n_views = df.groupby("Study_id").size().rename("n_views")
    if split_path is not None:
        split = pd.read_csv(split_path, dtype={"Subject_id": str})
        split.columns = [c.strip().lower() for c in split.columns]
        subj2group = dict(zip(split["subject_id"], split["group"]))
        df["group"] = df["Subject_id"].map(subj2group)
        if group != "all":
            df = df[df["group"] == group]
    studies = df.drop_duplicates(["Subject_id", "Study_id"]).set_index("Study_id").copy()
    studies["n_views"] = n_views.reindex(studies.index).values
    return studies[["Subject_id"] + labels + ["n_views"]]


def load_truth_inline(path: Path, labels=None) -> pd.DataFrame:
    """Read ground truth from embedded ``<label>__label`` columns in a prediction CSV."""
    labels = list(labels or DEFAULT_LABELS)
    p = pd.read_csv(path, dtype={"Subject_id": str, "Study_id": str})
    lab_cols = {lab: f"{lab}__label" for lab in labels}
    if not all(c in p.columns for c in lab_cols.values()):
        raise ValueError(f"{path} is missing inline '<label>__label' columns")
    if "Subject_id" not in p.columns:
        raise ValueError(f"{path} requires 'Subject_id' for patient-clustered bootstrap")
    t = pd.DataFrame({
        "Subject_id": p["Subject_id"].astype(str),
        "Study_id": p["Study_id"].astype(str),
    })
    for lab, col in lab_cols.items():
        t[lab] = p[col].astype(float)
    t = t.drop_duplicates("Study_id").set_index("Study_id")
    t["n_views"] = p["n_views"].values if "n_views" in p.columns and len(p) == len(t) else 1
    return t[["Subject_id"] + labels + ["n_views"]]


def load_pred(path: Path, truth: pd.DataFrame, labels=None) -> pd.DataFrame:
    labels = list(labels or DEFAULT_LABELS)
    p = pd.read_csv(path, dtype={"Subject_id": str, "Study_id": str})
    missing = [c for c in labels if c not in p.columns]
    if missing:
        raise ValueError(f"{path} is missing class columns: {missing}")
    if "Study_id" not in p.columns:
        raise ValueError(f"{path} is missing 'Study_id' column")
    p = p[["Study_id"] + labels].copy()
    p[labels] = p[labels].astype(float)
    if p["Study_id"].duplicated().any():
        p = p.groupby("Study_id", as_index=False)[labels].mean()
    p = p.set_index("Study_id").reindex(truth.index)
    cover = float(p.notna().all(axis=1).mean())
    if cover < 0.5:
        raise ValueError(f"{path} has insufficient study coverage: {cover:.1%}")
    return p


def macro_auc(y: np.ndarray, s: np.ndarray, labels=None):
    labels = list(labels or DEFAULT_LABELS)
    per = {}
    for i, lab in enumerate(labels):
        if y[:, i].min() == y[:, i].max():
            continue
        per[lab] = float(roc_auc_score(y[:, i], s[:, i]))
    return per, (float(np.mean(list(per.values()))) if per else float("nan"))


def clustered_bootstrap(y, s, groups, n_boot: int, seed: int = 20261104, labels=None):
    """Patient-clustered bootstrap resampling whole patients with replacement."""
    labels = list(labels or DEFAULT_LABELS)
    rng = np.random.default_rng(seed)
    subjects = np.array(sorted(set(groups)))
    idx_by_subj = {sub: np.flatnonzero(groups == sub) for sub in subjects}
    reps = []
    for _ in range(n_boot):
        pick = rng.choice(subjects, size=len(subjects), replace=True)
        rows = np.concatenate([idx_by_subj[sub] for sub in pick])
        per, macro = macro_auc(y[rows], s[rows], labels)
        reps.append((macro, per))
    macros = np.array([r[0] for r in reps], dtype=float)
    per_reps = {lab: np.array([r[1].get(lab, np.nan) for r in reps], dtype=float) for lab in labels}
    return macros, per_reps


def ci(arr, lo: float = 2.5, hi: float = 97.5):
    a = arr[~np.isnan(arr)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(a, lo)), float(np.percentile(a, hi)))


def decide(delta: float, lo: float, hi: float, per_delta: dict, mde: dict = None, labels=None) -> dict:
    """Pre-registered verdict: check CI exclusion of 0, MDE threshold, and per-class regressions."""
    labels = list(labels or DEFAULT_LABELS)
    if mde is None:
        mde_macro_opt = 0.008
        mde_opt = {k: 0.03 for k in labels}
    else:
        mde_macro_opt = mde["macro_mde_optimistic"]
        mde_opt = {r["class"]: r["mde"] for r in mde["per_class"]}

    collapses = [k for k, v in per_delta.items() if v < -mde_opt.get(k, 0.03)]
    if lo > 0 and delta >= mde_macro_opt:
        decision = "adopt"
        reason = f"95% CI excludes 0 and delta {delta:+.4f} >= macro MDE {mde_macro_opt:.4f}"
    elif lo > 0:
        decision = "weak_positive"
        reason = f"95% CI excludes 0, but delta {delta:+.4f} < macro MDE {mde_macro_opt:.4f}"
    elif hi < 0:
        decision = "reject"
        reason = f"95% CI lies entirely below 0 ({delta:+.4f})"
    else:
        decision = "no_evidence"
        reason = f"95% CI crosses 0 [{lo:+.4f}, {hi:+.4f}]; difference not statistically resolvable"
    if collapses:
        reason += f"; warning: per-class drop exceeds MDE on {', '.join(collapses)}"
    return {
        "decision": decision,
        "reason": reason,
        "macro_mde": mde_macro_opt,
        "collapsed_classes": collapses,
    }


def evaluate_predictions(
    truth: pd.DataFrame,
    cand: pd.DataFrame,
    ctrl: pd.DataFrame = None,
    labels=None,
    n_boot: int = 2000,
    seed: int = 20261104,
    mde: dict = None,
    group_name: str = "all",
    cand_label: str = "candidate",
    ctrl_label: str = "control",
) -> dict:
    labels = list(labels or DEFAULT_LABELS)
    valid = np.array(cand.notna().all(axis=1).to_numpy(), dtype=bool, copy=True)
    if ctrl is not None:
        valid &= ctrl.notna().all(axis=1).to_numpy()
    truth = truth[valid]
    cand = cand[valid]
    if ctrl is not None:
        ctrl = ctrl[valid]

    y = truth[labels].to_numpy(dtype=float)
    groups = truth["Subject_id"].to_numpy()
    s_c = cand[labels].to_numpy(dtype=float)
    per_c, macro_c = macro_auc(y, s_c, labels)
    boot_c, per_boot_c = clustered_bootstrap(y, s_c, groups, n_boot, seed, labels)

    result = {
        "group": group_name,
        "n_studies": int(len(truth)),
        "n_patients": int(truth["Subject_id"].nunique()),
        "candidate": {
            "path": cand_label,
            "per_class": {k: round(v, 6) for k, v in per_c.items()},
            "macro_auc": round(macro_c, 6),
            "macro_ci": [round(x, 6) for x in ci(boot_c)],
            "per_class_ci": {k: [round(x, 6) for x in ci(v)] for k, v in per_boot_c.items()},
        },
    }

    nv = truth["n_views"].to_numpy()
    strata = {}
    for name, mask in (("single_view", nv == 1), ("multi_view", nv >= 2)) if len(set(nv)) > 1 else ():
        _, m = macro_auc(y[mask], s_c[mask], labels)
        strata[name] = {"n_studies": int(mask.sum()), "macro_auc": round(m, 6)}
    result["candidate"]["strata"] = strata

    if ctrl is not None:
        s_k = ctrl[labels].to_numpy(dtype=float)
        per_k, macro_k = macro_auc(y, s_k, labels)
        boot_k, per_boot_k = clustered_bootstrap(y, s_k, groups, n_boot, seed, labels)

        delta_macro = macro_c - macro_k
        diffs = boot_c - boot_k
        d_lo, d_hi = ci(diffs)
        per_delta, per_delta_ci = {}, {}
        for lab in labels:
            if lab in per_c and lab in per_k:
                per_delta[lab] = round(per_c[lab] - per_k[lab], 6)
                per_delta_ci[lab] = [round(x, 6) for x in ci(per_boot_c[lab] - per_boot_k[lab])]

        verdict = decide(delta_macro, d_lo, d_hi, per_delta, mde, labels)
        result["control"] = {
            "path": ctrl_label,
            "per_class": {k: round(v, 6) for k, v in per_k.items()},
            "macro_auc": round(macro_k, 6),
            "macro_ci": [round(x, 6) for x in ci(boot_k)],
        }
        result["comparison"] = {
            "delta_macro": round(delta_macro, 6),
            "delta_ci": [round(d_lo, 6), round(d_hi, 6)],
            "per_class_delta": per_delta,
            "per_class_delta_ci": per_delta_ci,
            "verdict": verdict,
        }
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Patient-clustered paired AUROC evaluator.")
    ap.add_argument("--manifest", default=None, help="Ground-truth manifest CSV (unless --truth-inline).")
    ap.add_argument("--split", default=None, help="Optional patient split CSV.")
    ap.add_argument("--group", default="all")
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--pred", required=True, help="Candidate prediction CSV.")
    ap.add_argument("--control", default=None, help="Optional control prediction CSV for paired comparison.")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261104)
    ap.add_argument("--out", default=None)
    ap.add_argument("--truth-inline", action="store_true", help="Read '<label>__label' columns from --pred.")
    ap.add_argument("--mde-file", default=None, help="Optional MDE JSON file from evaluation.mde.")
    args = ap.parse_args(argv)

    labels = args.labels or DEFAULT_LABELS
    if args.truth_inline:
        truth = load_truth_inline(Path(args.pred), labels)
    else:
        if not args.manifest:
            raise SystemExit("Either --manifest or --truth-inline must be provided.")
        truth = load_truth(Path(args.manifest), Path(args.split) if args.split else None, args.group, labels)

    cand = load_pred(Path(args.pred), truth, labels)
    ctrl = load_pred(Path(args.control), truth, labels) if args.control else None
    mde = json.loads(Path(args.mde_file).read_text(encoding="utf-8")) if args.mde_file else None

    result = evaluate_predictions(
        truth, cand, ctrl,
        labels=labels, n_boot=args.n_boot, seed=args.seed, mde=mde,
        group_name=args.group, cand_label=str(args.pred), ctrl_label=str(args.control or ""),
    )
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== Group {result['group']}: {result['n_studies']} studies / {result['n_patients']} patients ===")
    print(f"Candidate Macro-AUROC: {result['candidate']['macro_auc']:.6f}  95% CI {result['candidate']['macro_ci']}")
    if "comparison" in result:
        c = result["comparison"]
        print(f"Control Macro-AUROC:   {result['control']['macro_auc']:.6f}")
        print(f"Paired Delta:          {c['delta_macro']:+.6f}  95% CI {c['delta_ci']}")
        print(f"Verdict:               {c['verdict']['decision']} — {c['verdict']['reason']}")


if __name__ == "__main__":
    main()
