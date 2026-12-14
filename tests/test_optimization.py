import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from src.data import StudyDataset, collate_studies
from src.engine import forward_studies, infer_loader, infer_models_loader
from src.labels import CLASS_NAMES
from src.model import build_model
from src.transforms import build_transforms


def dataset(tmp_path, labeled=True):
    rows = []
    for study, count in enumerate([2, 3]):
        for view in range(count):
            name = f"{study}_{view}.png"
            Image.fromarray(np.full((64, 48, 3), 40 + study * 80 + view, np.uint8)).save(tmp_path / name)
            row = {"image": name, "Subject_id": str(study), "Study_id": f"00{study}"}
            if labeled:
                row.update({c: int(i == study) for i, c in enumerate(CLASS_NAMES)})
            rows.append(row)
    return StudyDataset(pd.DataFrame(rows), tmp_path, build_transforms(64), labeled=labeled)


def test_shared_validation_reads_each_study_once_and_preserves_predictions(tmp_path):
    ds = dataset(tmp_path)
    first, second = build_model("resnet18", dropout=0).eval(), build_model("resnet18", dropout=0).eval()
    expected = [infer_loader(m, DataLoader(ds, batch_size=2, collate_fn=collate_studies),
                             torch.device("cpu"), view_batch_size=2)[0] for m in [first, second]]
    calls = []
    class CountingDataset:
        def __len__(self):
            return len(ds)
        def __getitem__(self, index):
            calls.append(index)
            return ds[index]
    actual, targets, keys = infer_models_loader(
        [first, second], DataLoader(CountingDataset(), batch_size=2, collate_fn=collate_studies),
        torch.device("cpu"), view_batch_size=2)
    assert calls == [0, 1]
    assert keys == [("0", "000"), ("1", "001")] and targets.shape == (2, 10)
    for x, y in zip(actual, expected):
        np.testing.assert_allclose(x, y, atol=1e-7)


def test_metadata_labels_do_not_alias_and_unlabeled_targets_stay_zero(tmp_path):
    ds = dataset(tmp_path)
    ds[0][1].fill_(0)
    assert ds[0][1].sum() == 1
    assert dataset(tmp_path, labeled=False)[0][1].sum() == 0


def test_many_view_tta_never_transfers_or_encodes_more_than_chunk_size(monkeypatch):
    model = build_model("resnet18", dropout=0).eval()
    sizes = []
    original = model.encode_images
    def encode(images):
        sizes.append(len(images))
        return original(images)
    model.encode_images = encode
    images = torch.randn(17, 3, 64, 64)
    groups = torch.zeros(17, dtype=torch.long)
    transfers = []
    original_to = torch.Tensor.to
    def tracked_to(tensor, *args, **kwargs):
        if tensor.ndim == 4:
            transfers.append(len(tensor))
        return original_to(tensor, *args, **kwargs)
    with torch.inference_mode():
        expected = (model(images, groups, 1) + model(images.flip(-1), groups, 1)) / 2
        sizes.clear()
        monkeypatch.setattr(torch.Tensor, "to", tracked_to)
        actual = forward_studies(model, images, groups, 1, 3, True)
    assert max(sizes) == 3 and sum(sizes) == 34
    assert max(transfers) == 3 and sum(transfers) == 17
    assert torch.allclose(actual, expected, atol=1e-5)


def test_training_profile_uses_real_data_chain(tmp_path):
    from scripts.make_synthetic import make_dataset
    from scripts.prepare_data import main as prepare
    from scripts.profile_training import main as profile
    raw, prepared = tmp_path / "raw", tmp_path / "prepared"
    images = make_dataset(raw, n_train=12, n_val=10, n_test=2)
    prepare(["--images", str(images), "--train-csv", str(raw / "train.csv"),
             "--val-csv", str(raw / "val.csv"), "--test-csv", str(raw / "test.csv"), "--out", str(prepared)])
    report = profile(["--steps", "2", "--warmup-batches", "1", "--report", str(tmp_path / "profile.json"),
                      "--train-csv", str(prepared / "train.csv"), "--arch", "resnet18", "--img-size", "64",
                      "--batch-size", "3", "--accum-steps", "2", "--device", "cpu"])
    assert report["train_studies"] == 6 and report["train_images"] >= 6
    assert report["measured_optimizer_updates"] == 1 and report["train_seconds"] > 0
    assert report["estimated_train_only_epoch_seconds"] > 0
    assert not (tmp_path / "best.pth").exists()
