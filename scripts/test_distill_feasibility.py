"""Frozen CPU experiment: learned teachers, grouped synthetic holdout, KD controls.

This tests optimization feasibility on latent vectors, not chest X-ray accuracy.
All model choices and budgets below are fixed before examining the test set.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

from src.distillation import DistillationLoss


SETTINGS = {
    "dataset_seed": 20261014, "seeds": [11, 29, 47],
    "patients": {"train": 600, "val": 150, "test": 300},
    "studies_per_patient": 2, "input_dim": 24, "classes": 10,
    "teacher_widths": [96, 64], "student_widths": [16],
    "teacher_epochs": 80, "student_epochs": 60, "batch_size": 128,
    "teacher_lr": 0.003, "student_lr": 0.003, "weight_decay": 0.003,
    "alpha": 0.5, "temperature": 2.0,
    "selection": "fixed_epochs_no_test_or_val_tuning",
}


def fingerprint_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def make_data(settings=SETTINGS):
    rng = np.random.default_rng(settings["dataset_seed"])
    n_patients = sum(settings["patients"].values())
    dim = settings["input_dim"]
    studies = settings["studies_per_patient"]
    patient_ids = np.repeat(np.arange(n_patients), studies)
    patient_features = rng.normal(size=(n_patients, dim))
    x = patient_features[patient_ids] + 0.25 * rng.normal(size=(len(patient_ids), dim))
    # The generating function is never given to either learned teacher.
    hidden = np.tanh(x @ rng.normal(size=(dim, 48)) / np.sqrt(dim))
    latent_logits = hidden @ rng.normal(size=(48, settings["classes"])) / np.sqrt(48)
    latent_logits = 2.0 * latent_logits + np.linspace(-1.4, 0.2, settings["classes"])
    probabilities = 1.0 / (1.0 + np.exp(-latent_logits))
    labels = (rng.random(probabilities.shape) < probabilities).astype(np.float32)
    split_patients = rng.permutation(n_patients)
    result, start = {}, 0
    for name, count in settings["patients"].items():
        chosen = split_patients[start:start + count]
        mask = np.isin(patient_ids, chosen)
        result[name] = {
            "x": torch.from_numpy(x[mask].astype(np.float32)),
            "y": torch.from_numpy(labels[mask]),
            "patient_ids": patient_ids[mask].copy(),
            "patient_set": set(chosen.tolist()),
        }
        start += count
    return result


def make_model(widths, settings=SETTINGS):
    layers, previous = [], settings["input_dim"]
    for width in widths:
        layers.extend([nn.Linear(previous, width), nn.Tanh()])
        previous = width
    layers.append(nn.Linear(previous, settings["classes"]))
    return nn.Sequential(*layers)


def state_fingerprint(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def batch_plan(samples, epochs, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(samples) for _ in range(epochs)])


def fit(model, data, order, settings, learning_rate, teacher_logits=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=settings["weight_decay"])
    alpha = settings["alpha"] if teacher_logits is not None else 0.0
    criterion = DistillationLoss(nn.BCEWithLogitsLoss(), alpha, settings["temperature"])
    model.train()
    for epoch_order in order:
        for offset in range(0, len(epoch_order), settings["batch_size"]):
            indices = torch.from_numpy(epoch_order[offset:offset + settings["batch_size"]])
            optimizer.zero_grad(set_to_none=True)
            prediction = model(data["x"][indices])
            teacher = None if teacher_logits is None else teacher_logits[indices]
            loss = criterion(prediction, data["y"][indices], teacher)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite latent experiment training loss")
            loss.backward()
            optimizer.step()
    model.eval()
    return model


@torch.inference_mode()
def evaluate(model, data):
    probabilities = model(data["x"]).sigmoid().numpy()
    labels = data["y"].numpy()
    per_class = [float(roc_auc_score(labels[:, i], probabilities[:, i]))
                 if len(np.unique(labels[:, i])) == 2 else None
                 for i in range(labels.shape[1])]
    defined = [score for score in per_class if score is not None]
    return {"macro_auc": float(np.mean(defined)) if defined else None,
            "per_class_auc": per_class,
            "positive_studies": labels.sum(0).astype(int).tolist(),
            "auc_defined_classes": len(defined)}


def run_seed(data, seed, settings=SETTINGS):
    train = data["train"]
    teacher_order = batch_plan(len(train["x"]), settings["teacher_epochs"], seed + 1000)
    student_order = batch_plan(len(train["x"]), settings["student_epochs"], seed + 2000)
    torch.manual_seed(seed + 3000)
    wide = fit(make_model(settings["teacher_widths"], settings), train, teacher_order,
                 settings, settings["teacher_lr"])
    torch.manual_seed(seed + 4000)
    linear = fit(make_model([], settings), train, teacher_order,
               settings, settings["teacher_lr"])
    with torch.inference_mode():
        wide_logits = wide(train["x"]).detach().clone()
        linear_logits = linear(train["x"]).detach().clone()
    # Shuffle entire patient bags, preserving within-patient ordering and label correlations.
    count = len(train["x"]) // settings["studies_per_patient"]
    permutation = np.random.default_rng(seed + 5000).permutation(count)
    positions = (permutation[:, None] * settings["studies_per_patient"]
                 + np.arange(settings["studies_per_patient"])[None, :]).reshape(-1)
    shuffled_logits = wide_logits[torch.from_numpy(positions)]
    torch.manual_seed(seed + 6000)
    prototype = make_model(settings["student_widths"], settings)
    initial_hash = state_fingerprint(prototype)
    targets = {"hard_only": None, "kd_wide": wide_logits,
               "kd_linear": linear_logits, "shuffled_teacher_kd": shuffled_logits}
    trained, audits = {}, {}
    for name, logits in targets.items():
        student = copy.deepcopy(prototype)
        audits[name] = {"initial_state_sha256": state_fingerprint(student),
                       "batch_plan_sha256": fingerprint_array(student_order),
                       "optimizer_steps": settings["student_epochs"] *
                       int(np.ceil(len(train["x"]) / settings["batch_size"]))}
        trained[name] = fit(student, train, student_order, settings,
                            settings["student_lr"], logits)
    # Test evaluation happens only after every arm has finished; no selection follows it.
    teachers = {name: {split: evaluate(model, data[split]) for split in ("val", "test")}
                for name, model in (("wide_mlp_teacher", wide), ("linear_teacher", linear))}
    students = {name: {split: evaluate(model, data[split]) for split in ("val", "test")}
                for name, model in trained.items()}
    baseline = students["hard_only"]["test"]["macro_auc"]
    differences = {name: result["test"]["macro_auc"] - baseline
                   for name, result in students.items() if name != "hard_only"}
    return {"seed": seed, "teachers": teachers, "students": students,
            "paired_test_macro_auc_differences": differences, "student_budget_audit": audits,
            "all_student_initializations_match": all(v["initial_state_sha256"] == initial_hash
                                                     for v in audits.values()),
            "wide_teacher_exceeds_hard_student_on_test":
                teachers["wide_mlp_teacher"]["test"]["macro_auc"] > baseline}


def run_experiment(settings=SETTINGS):
    torch.set_num_threads(1)
    began = time.perf_counter()
    data = make_data(settings)
    overlap = {}
    names = list(data)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap[f"{first}/{second}"] = len(data[first]["patient_set"] & data[second]["patient_set"])
    if any(overlap.values()):
        raise RuntimeError("Synthetic patients leaked between splits")
    results = [run_seed(data, seed, settings) for seed in settings["seeds"]]
    differences = {}
    for name in ("kd_wide", "kd_linear", "shuffled_teacher_kd"):
        values = [row["paired_test_macro_auc_differences"][name] for row in results]
        differences[name] = {"mean_delta_auc": float(np.mean(values)),
                             "per_seed_delta_auc": values,
                             "positive_seeds": sum(value > 0 for value in values)}
    return {"experiment": "nonlinear_latent_multilabel_kd_frozen_v1",
            "settings": settings, "settings_sha256": hashlib.sha256(
                json.dumps(settings, sort_keys=True).encode()).hexdigest(),
            "data_audit": {"patient_overlap": overlap,
                "splits": {name: {"patients": len(item["patient_set"]),
                    "studies": len(item["x"]), "features_sha256": fingerprint_array(item["x"].numpy()),
                    "labels_sha256": fingerprint_array(item["y"].numpy())} for name, item in data.items()}},
            "results": results, "summary": differences,
            "elapsed_seconds": time.perf_counter() - began,
            "limits": ["Synthetic latent vectors, no real chest X-rays, no external pretrained weights.",
                "Three initialization/order seeds on one fixed grouped dataset; no clinical/generalization claim.",
                "Teacher names describe architecture choices, not guaranteed teacher performance.",
                "No test-guided tuning or reruns to improve reported scores; fixed epochs, equal student budgets.",
                "This does not measure MedSigLIP quality, image preprocessing, multi-view caching, or GPU resources."]}


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", default="reports/latent_distill_feasibility.json")
    args = parser.parse_args(argv)
    report = run_experiment()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"report": str(output), "seconds": report["elapsed_seconds"],
                      "summary": report["summary"]}, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
