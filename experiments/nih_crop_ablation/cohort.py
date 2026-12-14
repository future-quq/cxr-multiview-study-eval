"""Portable NIH ChestX-ray14 cohort construction & frozen protocol generator.

Configure paths via environment variables before running:
  - NIH_DATA_DIR: Directory containing ``original_png/`` and output view cache (default: ``./data/nih_crop_ablation``)
  - NIH_META_CSV: Path to NIH ``Data_Entry_2017_v2020.csv`` or ``.csv.gz``
  - NIH_WEIGHTS_PATH: Path to ImageNet-22K->1K ConvNeXt-Tiny 384 checkpoint (``convnext_tiny_22k_1k_384.pth``)
  - NIH_OUT_DIR: Directory to write ``cohort.csv``, ``protocol.json``, checkpoints, and ``results.json``
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(os.environ.get("NIH_OUT_DIR", Path(__file__).resolve().parent / "outputs"))
DATA = Path(os.environ.get("NIH_DATA_DIR", Path(__file__).resolve().parent / "data"))
META = Path(os.environ.get("NIH_META_CSV", DATA / "Data_Entry_2017_v2020.csv"))
WEIGHTS = Path(os.environ.get("NIH_WEIGHTS_PATH", DATA / "convnext_tiny_22k_1k_384.pth"))
WEIGHT_SHA = "f22f8850dcded245f4ae3bc402bbde9c6f5e4e23e76dfaea3aadb75aa9d3705a"

LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Pneumonia", "Pneumothorax"]
SIZES = {"train": (2200, 95), "dev": (550, 30), "test": (1100, 60)}
SEEDS = [20261107, 20261108, 20261109]
ARMS = ["single_full", "three_full", "full_two_local"]
EPOCHS, BATCH, SIZE = 4, 16, 384


def sha(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(path, value) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / path
    tmp = target.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
    tmp.replace(target)


def prepare(exclude_patients=None) -> pd.DataFrame:
    """Build a patient-isolated, label-enriched 7-class NIH cohort (1 image per patient)."""
    OUT.mkdir(parents=True, exist_ok=True)
    if WEIGHTS.exists():
        assert sha(WEIGHTS) == WEIGHT_SHA, "Unexpected ConvNeXt-Tiny weight SHA-256"
    excluded = set(exclude_patients or ())
    f = pd.read_csv(META, usecols=["Image Index", "Finding Labels", "Patient ID", "View Position"])
    assert f["Image Index"].is_unique
    if excluded:
        f = f[~f["Patient ID"].isin(excluded)]
    f = f.sort_values(["Patient ID", "Image Index"])

    rng = np.random.default_rng(SEEDS[0])
    f = f.iloc[rng.permutation(len(f))].reset_index(drop=True)
    dummies = f["Finding Labels"].str.get_dummies(sep="|")
    for lab in LABELS:
        f[lab] = dummies[lab] if lab in dummies.columns else 0

    patients = rng.permutation(np.sort(f["Patient ID"].unique()))
    cut = np.cumsum([int(len(patients) * 0.60), int(len(patients) * 0.17)])
    tables = []
    for (name, (size, minimum)), ids in zip(SIZES.items(), np.split(patients, cut)):
        q = f[f["Patient ID"].isin(ids)].reset_index(drop=True)
        y = q[LABELS].to_numpy()
        chosen = []
        used = set()
        for j in np.argsort(y.sum(0)):
            need = max(0, minimum - int(y[chosen, j].sum()))
            avail = q[(y[:, j] == 1) & ~q["Patient ID"].isin(used)].drop_duplicates("Patient ID")
            assert len(avail) >= need, (name, LABELS[j], need, len(avail))
            chosen.extend(avail.index[:need])
            used.update(avail["Patient ID"].iloc[:need])
        fill = q[~q["Patient ID"].isin(used)].drop_duplicates("Patient ID")
        chosen.extend(fill.index[: size - len(chosen)])
        part = q.loc[chosen].copy()
        assert len(part) == size and part["Patient ID"].is_unique and (part[LABELS].sum() >= minimum).all()
        part["split"] = name
        tables.append(part)

    frame = pd.concat(tables).rename(
        columns={"Image Index": "image", "Patient ID": "patient", "View Position": "view"}
    )
    assert frame.patient.is_unique and set(frame.patient).isdisjoint(excluded)
    frame = frame[["split", "patient", "image", "view", *LABELS]].sort_values(["split", "patient"])

    path = OUT / "cohort.csv"
    content = frame.to_csv(index=False, lineterminator="\n").encode()
    if path.exists():
        assert path.read_bytes() == content, "Cohort file differs from frozen protocol"
    else:
        path.write_bytes(content)

    protocol = dict(
        dataset="NIH ChestX-ray14, NIH Clinical Center, original PNG",
        source="https://nihcc.app.box.com/v/ChestXray-NIHCC",
        metadata_sha256=sha(META),
        cohort_sha256=sha(path),
        prior_nih_patients_excluded=len(excluded),
        weights_sha256=WEIGHT_SHA,
        cohort={role: dict(patients=len(g), positives=g[LABELS].sum().to_dict()) for role, g in frame.groupby("split")},
        labels=LABELS,
        arms=ARMS,
        seeds=SEEDS,
        epochs=EPOCHS,
        batch=BATCH,
        resolution=SIZE,
        geometry="two square windows at x=.30 and .70, vertically centered, side .75 of shorter dimension",
        primary="patient paired test Macro-AUROC: full_two_local minus three_full; fixed last epoch",
        secondary="local minus single and common single-full evaluation; per-label AUC",
        optimization="AdamW trunk=2e-5, head=2e-4, wd=.01, cosine, BCE, grad clip 1; BF16 encoder and FP32 head",
        evaluation="2000 paired patient bootstrap draws; three seeds; one image per patient",
        scope="public NIH only; label-enriched cohort; no test-driven selection",
    )
    if (OUT / "protocol.json").exists():
        assert json.loads((OUT / "protocol.json").read_text("utf-8")) == protocol
    else:
        put("protocol.json", protocol)
    return frame


if __name__ == "__main__":
    cohort = prepare()
    print(json.dumps(cohort.groupby("split").size().to_dict(), indent=2))
