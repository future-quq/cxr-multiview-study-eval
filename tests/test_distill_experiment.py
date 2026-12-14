"""Independent invariants for synthetic grouped experiments; no score assertion."""
import importlib.util
from pathlib import Path

import numpy as np
import torch


def load_experiment():
    path = Path(__file__).resolve().parents[1] / "scripts" / "test_distill_feasibility.py"
    spec = importlib.util.spec_from_file_location("latent_experiment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_grouped_split_is_independent_and_reproducible():
    module = load_experiment()
    data = module.make_data()
    repeated = module.make_data()
    names = list(data)
    for i, first in enumerate(names):
        assert torch.equal(data[first]["x"], repeated[first]["x"])
        assert torch.equal(data[first]["y"], repeated[first]["y"])
        _, counts = np.unique(data[first]["patient_ids"], return_counts=True)
        assert np.all(counts == 2)
        for second in names[i + 1:]:
            assert not data[first]["patient_set"] & data[second]["patient_set"]


def test_batch_budget_contains_each_training_study_once_per_epoch():
    module = load_experiment()
    plan = module.batch_plan(17, 4, 3)
    assert np.array_equal(plan, module.batch_plan(17, 4, 3))
    assert all(np.array_equal(np.sort(row), np.arange(17)) for row in plan)
    assert not np.array_equal(plan, module.batch_plan(17, 4, 4))


def test_no_test_selection_and_identical_student_budget():
    module = load_experiment()
    settings = dict(module.SETTINGS, patients={"train": 16, "val": 8, "test": 8},
                    teacher_epochs=2, student_epochs=2, batch_size=8, seeds=[11])
    row = module.run_seed(module.make_data(settings), 11, settings)
    audits = list(row["student_budget_audit"].values())
    assert row["all_student_initializations_match"]
    assert len({entry["batch_plan_sha256"] for entry in audits}) == 1
    assert {entry["optimizer_steps"] for entry in audits} == {8}
    assert set(row["students"]) == {"hard_only", "kd_wide", "kd_linear", "shuffled_teacher_kd"}
    assert settings["selection"] == "fixed_epochs_no_test_or_val_tuning"
