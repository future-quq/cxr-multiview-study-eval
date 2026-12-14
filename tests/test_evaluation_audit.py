"""Unit tests for the Layer-0 patient-level statistical audit & MDE toolkit."""
import math
import numpy as np
import pandas as pd
import pytest

from evaluation.check_split import verify_split
from evaluation.evaluate import decide, evaluate_predictions, load_pred, load_truth
from evaluation.mde import compute_mde, hanley_se, norm_ppf

MINI_LABELS = ["ClassA", "ClassB", "ClassC"]


def _synthetic_cohort(tmp_path, n_patients=40, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    split_rows = []
    study_counter = 0
    for pid in range(n_patients):
        subj = f"subj_{pid:03d}"
        split_rows.append({"Subject_id": subj, "group": "A" if pid < n_patients // 2 else "C"})
        n_studies = 1 if pid % 3 == 0 else 2
        for _ in range(n_studies):
            study_counter += 1
            sid = f"study_{study_counter:04d}"
            y = [int(rng.random() < p) for p in (0.3, 0.4, 0.5)]
            n_views = 1 if study_counter % 2 == 0 else 2
            for v in range(n_views):
                rows.append({
                    "image": f"{subj}/{sid}/v{v}.png",
                    "Subject_id": subj,
                    "Study_id": sid,
                    "ClassA": y[0],
                    "ClassB": y[1],
                    "ClassC": y[2],
                })
    manifest = tmp_path / "manifest.csv"
    split = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    pd.DataFrame(split_rows).to_csv(split, index=False)
    return manifest, split


def test_verify_split_passes_and_catches_leakage(tmp_path):
    manifest, split = _synthetic_cohort(tmp_path)
    report = verify_split(manifest, split, labels=MINI_LABELS)
    assert all(report["checks"].values())
    assert len(report["groups"]) == 2

    # Introduce conflicting label inside the same multi-view study
    df = pd.read_csv(manifest)
    multi_sid = df.groupby("Study_id").size()
    target_sid = multi_sid[multi_sid > 1].index[0]
    first_idx = df.index[df["Study_id"] == target_sid][0]
    df.loc[first_idx, "ClassA"] = 1 - df.loc[first_idx, "ClassA"]
    bad_manifest = tmp_path / "bad_manifest.csv"
    df.to_csv(bad_manifest, index=False)
    with pytest.raises(AssertionError, match="Conflicting"):
        verify_split(bad_manifest, split, labels=MINI_LABELS)


def test_norm_ppf_and_hanley_se_accuracy():
    assert abs(norm_ppf(0.5)) < 1e-9
    assert abs(norm_ppf(0.975) - 1.9599639845) < 1e-6
    assert abs(norm_ppf(0.025) + 1.9599639845) < 1e-6
    assert abs(norm_ppf(0.80) - 0.8416212336) < 1e-6

    se_small = hanley_se(0.80, n_pos=50, n_neg=200)
    se_large = hanley_se(0.80, n_pos=500, n_neg=2000)
    assert se_small > se_large > 0
    assert math.isclose(se_small / se_large, math.sqrt(10), rel_tol=0.05)


def test_compute_mde_and_paired_evaluation_verdicts(tmp_path):
    manifest, split = _synthetic_cohort(tmp_path, n_patients=80, seed=7)
    truth = load_truth(manifest, split, group="C", labels=MINI_LABELS)
    mde = compute_mde(truth, labels=MINI_LABELS, design_effect=1.2, rho=0.85, group_name="C")
    assert mde["macro_mde_optimistic"] > 0
    assert mde["macro_mde_conservative"] >= mde["macro_mde_optimistic"]

    rng = np.random.default_rng(123)
    y = truth[MINI_LABELS].to_numpy(dtype=float)
    ctrl_scores = np.clip(0.35 * y + 0.65 * rng.random(y.shape), 0.0, 1.0)
    cand_scores = np.clip(0.85 * y + 0.15 * rng.random(y.shape), 0.0, 1.0)

    cand_csv = tmp_path / "cand.csv"
    ctrl_csv = tmp_path / "ctrl.csv"
    pd.DataFrame(cand_scores, columns=MINI_LABELS, index=truth.index).reset_index().to_csv(cand_csv, index=False)
    pd.DataFrame(ctrl_scores, columns=MINI_LABELS, index=truth.index).reset_index().to_csv(ctrl_csv, index=False)

    cand = load_pred(cand_csv, truth, labels=MINI_LABELS)
    ctrl = load_pred(ctrl_csv, truth, labels=MINI_LABELS)
    res = evaluate_predictions(truth, cand, ctrl, labels=MINI_LABELS, n_boot=200, seed=7, mde=mde, group_name="C")

    assert res["comparison"]["delta_macro"] > 0.1
    assert res["comparison"]["verdict"]["decision"] == "adopt"
    assert set(res["candidate"]["strata"]) == {"single_view", "multi_view"}

    # Check all four verdict branches directly
    assert decide(0.02, 0.005, 0.035, {"ClassA": 0.02}, mde=None, labels=MINI_LABELS)["decision"] == "adopt"
    assert decide(0.004, 0.001, 0.007, {"ClassA": 0.004}, mde=None, labels=MINI_LABELS)["decision"] == "weak_positive"
    assert decide(0.002, -0.005, 0.009, {"ClassA": 0.002}, mde=None, labels=MINI_LABELS)["decision"] == "no_evidence"
    assert decide(-0.02, -0.035, -0.005, {"ClassA": -0.02}, mde=None, labels=MINI_LABELS)["decision"] == "reject"
