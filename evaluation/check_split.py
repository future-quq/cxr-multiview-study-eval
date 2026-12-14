"""Layer-0: Verify zero-leakage integrity of patient-grouped splits.

Read-only verification of a multi-view study manifest and a patient-to-group split table.
Checks:
  1. Exact subject coverage between manifest and split table.
  2. Every Study_id belongs to exactly one Subject_id (no cross-patient studies).
  3. Labels are consistent across all images within the same study.
  4. All labels are binary {0, 1}.

Usage:
  python -m evaluation.check_split --manifest path/to/manifest.csv --split path/to/patient_split.csv
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

DEFAULT_LABELS = [
    "Enlarged Cardiomediastinum", "Pneumothorax", "Consolidation", "Pneumonia",
    "Edema", "Cardiomegaly", "Atelectasis", "Lung Opacity", "Pleural Effusion",
    "No Finding",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_split(manifest_path: Path, split_path: Path, labels=None) -> dict:
    labels = list(labels or DEFAULT_LABELS)
    df = pd.read_csv(manifest_path, dtype={"Subject_id": str, "Study_id": str})
    split = pd.read_csv(split_path, dtype={"Subject_id": str})
    split.columns = [c.strip().lower() for c in split.columns]
    if "subject_id" not in split.columns or "group" not in split.columns:
        raise ValueError("Split CSV must contain 'Subject_id' and 'group' columns")
    if split["subject_id"].duplicated().any():
        raise ValueError("Duplicate Subject_id found in split CSV")
    subj2group = dict(zip(split["subject_id"], split["group"]))

    checks = {}

    # 1. Exact subject set match
    subjects = set(df["Subject_id"])
    if subjects != set(subj2group):
        raise AssertionError(
            f"Subject mismatch: manifest={len(subjects)} vs split={len(subj2group)}, "
            f"missing={len(subjects - set(subj2group))}, extra={len(set(subj2group) - subjects)}"
        )
    checks["patients_match"] = True

    # 2. Every study maps to a single patient
    if df.groupby("Study_id")["Subject_id"].nunique().max() != 1:
        raise AssertionError("A Study_id spans multiple Subject_id values")
    checks["study_single_patient"] = True

    # 3. Labels consistent across all views of a study
    per_study = df.groupby("Study_id")[labels].nunique()
    if per_study.max().max() > 1:
        raise AssertionError("Conflicting image-level labels within the same Study_id")
    checks["labels_consistent_per_study"] = True

    # 4. Binary labels {0, 1}
    if not df[labels].isin([0, 1]).all().all():
        raise AssertionError("Non-binary label values encountered")
    checks["labels_binary"] = True

    studies = df.drop_duplicates(["Subject_id", "Study_id"]).copy()
    studies["group"] = studies["Subject_id"].map(subj2group)

    rows = []
    for g, part in sorted(studies.groupby("group"), key=lambda kv: str(kv[0])):
        row = {
            "group": str(g),
            "patients": int(part["Subject_id"].nunique()),
            "studies": int(len(part)),
            "images": int(df["Subject_id"].map(subj2group).eq(g).sum()),
        }
        for lab in labels:
            row[f"pos_{lab}"] = int(part[lab].sum())
        rows.append(row)

    return {
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "split": str(split_path),
        "split_sha256": sha256(split_path),
        "checks": checks,
        "groups": rows,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Verify patient-grouped split integrity.")
    ap.add_argument("--manifest", required=True, help="Study/image manifest CSV with Subject_id, Study_id, and binary label columns.")
    ap.add_argument("--split", required=True, help="Patient split CSV with Subject_id and group columns.")
    ap.add_argument("--labels", nargs="+", default=None, help="Optional label column names (defaults to 10 CXR classes).")
    ap.add_argument("--out", default=None, help="Optional output JSON report path.")
    args = ap.parse_args(argv)

    result = verify_split(Path(args.manifest), Path(args.split), args.labels)
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Split Integrity Checks ===")
    for k, v in result["checks"].items():
        print(f"  [{'OK' if v else 'FAIL'}] {k}")
    print("\n=== Group Summary ===")
    print(pd.DataFrame(result["groups"]).to_string(index=False))


if __name__ == "__main__":
    main()
