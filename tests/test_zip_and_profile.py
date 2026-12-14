import hashlib
import json
import pickle
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data import ImageIndex, StudyDataset, audit_splits, collate_studies, prepare_manifest, study_table
from src.distillation import sha256_file
from src.image_store import ImageStore
from src.labels import CLASS_NAMES, CLASS_IDS, ID_COLUMNS
from src.transforms import build_transforms


@pytest.fixture
def official_zip(tmp_path):
    root = tmp_path / "images"
    archive = tmp_path / "cxr.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for split, number in (("train", 1), ("valid", 2), ("test", 3)):
            rows = []
            for view in range(3 if split == "train" else 1):
                name = f"pic_{number}_{view}"
                rel = f"cxr_first/{split}/subject_{number:05d}/study_{number:05d}/{name}.png"
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((64, 48), number * 20 + view, np.uint8)).save(path)
                output.write(path, rel)
                row = dict(Dicom_id=name, Subject_id=f"subject_{number:05d}", Study_id=f"study_{number:05d}")
                if split != "test":
                    row["Predict_class"] = "2|9"
                rows.append(row)
            csv = pd.DataFrame(rows).to_csv(index=False).encode()
            (tmp_path / f"{split}.csv").write_bytes(csv)
            output.writestr(f"cxr_first/{split}.csv", csv)
    return root, archive


def test_zip_directory_pixels_and_windows_worker_roundtrip(official_zip, tmp_path):
    root, archive = official_zip
    a = prepare_manifest(tmp_path / "train.csv", ImageIndex(root))
    b = prepare_manifest(tmp_path / "train.csv", ImageIndex(archive))
    pd.testing.assert_frame_equal(a, b)
    ds = StudyDataset(b, archive, build_transforms(64))
    expected = StudyDataset(a, root, build_transforms(64))[0]
    assert torch.equal(ds[0][0], expected[0])
    # Start with a live ZIP handle, then exercise Windows spawn serialization.
    restored = pickle.loads(pickle.dumps(ds))
    assert torch.equal(restored[0][0], expected[0])
    batch = next(iter(DataLoader(ds, batch_size=1, num_workers=1, collate_fn=collate_studies)))
    assert torch.equal(batch[0], expected[0])
    store = ImageStore(archive)
    name = b.image.iloc[0]
    assert hashlib.sha256(store.read_bytes(name)).hexdigest() == sha256_file(root / name)


def test_archive_prepare_preserves_ids_views_and_rejects_missing_image(official_zip, tmp_path):
    from scripts.prepare_archive import main
    _, archive = official_zip
    out = tmp_path / "prepared"
    report = main(["--archive", str(archive), "--out", str(out)])
    assert report["splits"]["train"]["max_views"] == 3
    assert report["unreferenced_archive_images"] == 0
    assert report["patient_overlap"]["train/val"] == 0
    frame = pd.read_csv(out / "train.csv")
    assert frame.Subject_id.iloc[0] == "subject_00001"
    assert frame[CLASS_NAMES].iloc[0].sum() == 2
    frame.loc[0, "image"] = "missing.png"
    val = pd.read_csv(out / "val.csv")
    with pytest.raises(FileNotFoundError):
        audit_splits(frame, val, image_root=archive)


def test_profile_all_views_and_real_kd_cache_path(official_zip, tmp_path):
    from scripts.profile_training import main
    _, archive = official_zip
    frame = prepare_manifest(tmp_path / "train.csv", ImageIndex(archive))
    manifest = tmp_path / "manifest.csv"
    frame.to_csv(manifest, index=False)
    cache = tmp_path / "targets.csv"
    logits = study_table(frame)[ID_COLUMNS].copy()
    for column in CLASS_NAMES:
        logits[column] = 2.0
    logits.to_csv(cache, index=False)
    metadata = dict(format_version=1, scope="train_only", target_type="logits", classes=CLASS_NAMES,
                    class_ids=CLASS_IDS, view_policy="all_manifest_images", augmentation="deterministic_eval",
                    train_manifest_sha256=sha256_file(manifest), targets_sha256=sha256_file(cache),
                    preprocess={"synthetic_test": True}, teacher={"source": "unit_test", "weights_sha256": "a"*64}, studies=1)
    cache.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    arguments = ["--steps", "1", "--warmup-batches", "0", "--train-csv", str(manifest),
                 "--img-root", str(archive), "--arch", "resnet18", "--img-size", "64",
                 "--batch-size", "1", "--max-views", "1", "--device", "cpu",
                 "--report", str(tmp_path / "profile.json")]
    baseline = main(arguments)
    kd = main(arguments + ["--distill-cache", str(cache), "--distill-alpha", "0.3", "--distill-temperature", "2"])
    assert baseline["train_images"] == 1
    assert kd["train_images"] == 3 and kd["max_training_views"] == 0
    assert kd["deterministic_training"] and kd["distillation_fingerprint"]["targets_sha256"] == sha256_file(cache)
    assert baseline["loss"] != kd["loss"]
    metadata["scope"] = "val"
    cache.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="scope"):
        main(arguments + ["--distill-cache", str(cache), "--distill-alpha", "0.3"])


def test_zip_duplicate_members_rejected(tmp_path):
    archive = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("x.jpg", b"one")
        with pytest.warns(UserWarning):
            output.writestr("x.jpg", b"two")
    with pytest.raises(ValueError, match="duplicate"):
        ImageStore(archive)


def test_zip_training_reload_and_prediction_export(tmp_path):
    from scripts.make_synthetic import make_dataset
    from scripts.prepare_data import main as prepare
    from src.train import main as train
    from src.predict import main as predict
    raw, prepared = tmp_path / "raw", tmp_path / "prepared"
    images = make_dataset(raw, n_train=12, n_val=10, n_test=2)
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as output:
        for path in images.rglob("*.png"):
            output.write(path, path.relative_to(images).as_posix())
    prepare(["--images", str(archive), "--train-csv", str(raw / "train.csv"),
             "--val-csv", str(raw / "val.csv"), "--test-csv", str(raw / "test.csv"), "--out", str(prepared)])
    model = tmp_path / "model"
    train(["--train-csv", str(prepared / "train.csv"), "--val-csv", str(prepared / "val.csv"),
           "--arch", "resnet18", "--img-size", "64", "--batch-size", "4", "--epochs", "1",
           "--deterministic-training", "--device", "cpu", "--out", str(model)])
    submission = tmp_path / "submission.csv"
    predict(["--test-csv", str(prepared / "test.csv"), "--ckpt", str(model / "best.pth"),
             "--device", "cpu", "--submission-mode", "all", "--out", str(submission)])
    result = pd.read_csv(submission, dtype=str)
    assert len(result) == 20 and result.Study_id.nunique() == 2
    assert result.Study_id.str.startswith("0").all()


def test_zip_teacher_features_preserve_original_byte_fingerprint(official_zip, tmp_path, monkeypatch):
    import argparse
    from scripts import medical_teacher as teacher
    root, archive = official_zip
    frame = prepare_manifest(tmp_path / "train.csv", ImageIndex(archive))
    manifest = tmp_path / "manifest.csv"
    frame.to_csv(manifest, index=False)
    monkeypatch.setattr(teacher, "load_encoder", lambda args: (None, None, {"test_only": True}))
    monkeypatch.setattr(teacher, "encode_one", lambda encoder, processor, image, *args:
                        (np.array([np.asarray(image).mean()], dtype=np.float32), [1,3,64,64]))
    metadata = []
    for storage, filename in ((root, "directory.npz"), (archive, "zip.npz")):
        metadata.append(teacher.extract(argparse.Namespace(manifest=str(manifest), img_root=str(storage),
                         device="cpu", model="rad-dino", split="train", out=str(tmp_path / filename))))
    assert metadata[0]["image_paths_and_bytes_sha256"] == metadata[1]["image_paths_and_bytes_sha256"]
    with np.load(tmp_path / "directory.npz") as a, np.load(tmp_path / "zip.npz") as b:
        np.testing.assert_array_equal(a["features"], b["features"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA numerical regression")
def test_cuda_smoke_student_gradients_are_finite_without_network(monkeypatch, tmp_path):
    import argparse
    from scripts import medical_teacher as teacher
    encoder = torch.nn.Linear(1, 1).requires_grad_(False).to("cuda")
    monkeypatch.setattr(teacher, "load_encoder", lambda args: (encoder, None, {"test_only": True}))
    monkeypatch.setattr(teacher, "encode_one", lambda *args: (np.arange(8, dtype=np.float32), [1,3,518,518]))
    report = teacher.smoke(argparse.Namespace(device="cuda", model="rad-dino", out=str(tmp_path / "smoke.json")))
    assert report["passed"] and report["student_gradients_finite"]
    assert np.isfinite(report["student_gradient_l1"]) and report["student_gradient_l1"] > 0
