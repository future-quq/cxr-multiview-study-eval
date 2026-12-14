from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data import (ImageIndex, prepare_manifest, load_manifest, StudyDataset,
                      collate_studies, patient_split, audit_splits)
from src.engine import forward_studies
from src.ema import ModelEMA
from src.io_utils import checkpoint_payload, load_checkpoint, capture_rng, restore_rng
from src.labels import CLASS_NAMES, class_id
from src.losses import AsymmetricLoss, positive_weights
from src.metrics import calculate_metrics
from src.model import build_model, build_model_from_ckpt, ARCHITECTURES
from src.predict import combine_probabilities, make_submission, validate_submission
from src.train import train_epoch, parse_args
from src.transforms import build_transforms, LetterBox


def write_tree(root, subject="00001", study="000001", count=2):
    folder = root / f"subject_{subject}" / f"study_{study}"
    folder.mkdir(parents=True)
    for index in range(count):
        Image.fromarray(np.full((40, 20, 3), 100 + index, np.uint8)).save(folder / f"image_{index}.png")
    return folder


def write_long(path, rows):
    pd.DataFrame(rows, columns=["Subject_id", "Study_id", "Predict_class"]).to_csv(path, index=False)


def test_long_labels_expand_views_preserve_ids_and_no_finding(tmp_path):
    root = tmp_path / "images"
    write_tree(root)
    write_tree(root, "00002", "000002", 1)
    labels = tmp_path / "labels.csv"
    write_long(labels, [("00001", "000001", 1), ("00001", "000001", 7), ("00002", "000002", 10)])
    result = prepare_manifest(labels, ImageIndex(root))
    assert len(result) == 3
    assert result.Study_id.tolist() == ["000001", "000001", "000002"]
    assert result.Subject_id.tolist() == ["00001", "00001", "00002"]
    assert result[CLASS_NAMES[0]].tolist() == [1, 1, 0]
    assert result[CLASS_NAMES[6]].tolist() == [1, 1, 0]
    assert result["No Finding"].tolist() == [0, 0, 1]
    result.to_csv(tmp_path / "manifest.csv", index=False)
    assert load_manifest(tmp_path / "manifest.csv").Study_id.tolist() == result.Study_id.tolist()


@pytest.mark.parametrize("value", ["1.0", "1", "Enlarged Cardiomediastinum", "纵隔心影增大"])
def test_class_one_is_not_accidentally_class_ten(value):
    assert class_id(value) == 1


@pytest.mark.parametrize("value", [0, -1, -10, 11, "1.5", "nan", "Support Devices"])
def test_invalid_class_rejected(value):
    with pytest.raises(ValueError):
        class_id(value)


def test_wide_labels_exclude_metadata_and_support_devices(tmp_path):
    root = tmp_path / "images"
    folder = write_tree(root, count=1)
    row = {"Subject_id": "00001", "Study_id": "000001", "image": str(folder / "image_0.png"),
           "Support Devices": 1, "ViewPosition": 1, "PatientOrientation": 0}
    row.update({c: int(c == "No Finding") for c in CLASS_NAMES})
    path = tmp_path / "wide.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    result = prepare_manifest(path, ImageIndex(root))
    assert list(result.columns) == ["image", "Subject_id", "Study_id", *CLASS_NAMES]
    assert result["No Finding"].iloc[0] == 1


def test_inconsistent_wide_labels_fail(tmp_path):
    root = tmp_path / "images"
    write_tree(root)
    rows = []
    for i in range(2):
        row = {"Subject_id": "00001", "Study_id": "000001"}
        row.update({c: int(j == i) for j, c in enumerate(CLASS_NAMES)})
        rows.append(row)
    path = tmp_path / "bad.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match="不一致"):
        prepare_manifest(path, ImageIndex(root))


def test_uncertain_wide_labels_are_not_silently_negative(tmp_path):
    root = tmp_path / "images"
    write_tree(root)
    row = {"Subject_id": "00001", "Study_id": "000001", **{c: 0 for c in CLASS_NAMES}}
    row[CLASS_NAMES[0]] = -1
    path = tmp_path / "bad.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="不确定"):
        prepare_manifest(path, ImageIndex(root))


def test_image_resolution_uses_study_when_basenames_repeat(tmp_path):
    root = tmp_path / "images"
    write_tree(root, count=1)
    write_tree(root, "00002", "000002", count=1)
    index = ImageIndex(root)
    value = index.resolve("image_0.png", "00002", "000002")
    assert "subject_00002/study_000002" in value
    with pytest.raises(ValueError):
        index.resolve("image_0.png", "unknown", "unknown")


def test_repeated_positive_rows_do_not_duplicate_images(tmp_path):
    root = tmp_path / "images"
    write_tree(root, count=1)
    path = tmp_path / "long.csv"
    write_long(path, [("00001", "000001", 7)] * 3)
    result = prepare_manifest(path, ImageIndex(root))
    assert len(result) == 1 and result.Atelectasis.iloc[0] == 1


def test_json_multilabel_list(tmp_path):
    root = tmp_path / "images"
    write_tree(root, count=1)
    path = tmp_path / "long.csv"
    write_long(path, [("00001", "000001", "[2, 9]")])
    result = prepare_manifest(path, ImageIndex(root))
    assert result.Pneumothorax.iloc[0] == result["Pleural Effusion"].iloc[0] == 1


def test_packed_study_batch_has_no_padding(tmp_path):
    root = tmp_path / "images"
    write_tree(root, count=2)
    write_tree(root, "00002", "000002", count=1)
    path = tmp_path / "labels.csv"
    write_long(path, [("00001", "000001", 7), ("00002", "000002", 10)])
    df = prepare_manifest(path, ImageIndex(root))
    ds = StudyDataset(df, root, build_transforms(64))
    images, groups, y, keys = collate_studies([ds[0], ds[1]])
    assert images.shape == (3, 3, 64, 64)
    assert groups.tolist() == [0, 0, 1] and y.shape == (2, 10)
    assert keys == [("00001", "000001"), ("00002", "000002")]


def test_split_never_separates_same_patient():
    rows = []
    for p in range(30):
        for visit in range(2):
            for view in range(2):
                rows.append({"image": f"{p}_{visit}_{view}.png", "Subject_id": str(p), "Study_id": f"{p}_{visit}",
                             **{c: int(i == p % 10) for i, c in enumerate(CLASS_NAMES)}})
    df = pd.DataFrame(rows)
    train, val = patient_split(df, 0.2)
    assert len(train) + len(val) == len(df)
    assert not set(train.Subject_id) & set(val.Subject_id)
    assert audit_splits(train, val)["patient_overlap"]["train/val"] == 0


def test_split_audit_fails_duplicate_study():
    row = {"image": "a.png", "Subject_id": "001", "Study_id": "0001", **{c: 0 for c in CLASS_NAMES}}
    train = pd.DataFrame([row])
    val = train.copy()
    val["image"] = "b.png"
    with pytest.raises(ValueError, match="重复检查"):
        audit_splits(train, val)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_encoder_produces_ten_study_logits(arch):
    model = build_model(arch, dropout=0).eval()
    with torch.no_grad():
        logits = model(torch.randn(3, 3, 64, 64), torch.tensor([0, 0, 1]), 2)
    assert logits.shape == (2, 10) and torch.isfinite(logits).all()


@pytest.mark.parametrize("pooling", ["attention", "mean", "max"])
def test_pooling_permutation_invariance_and_single_view(pooling):
    model = build_model("resnet18", pooling, dropout=0).eval()
    features = torch.randn(5, 256)
    index = torch.tensor([0, 0, 1, 1, 2])
    permutation = torch.tensor([4, 1, 3, 0, 2])
    result = model.pool_features(features, index, 3)
    assert torch.allclose(result, model.pool_features(features[permutation], index[permutation], 3), atol=1e-6)
    assert torch.allclose(result[2], model.pool_features(features[4:])[0], atol=1e-6)


def test_attention_learns_from_study_labels():
    model = build_model("resnet18", dropout=0)
    features = torch.randn(4, 256, requires_grad=True)
    logits = model.pool_features(features, torch.tensor([0, 0, 1, 1]), 2)
    nn.BCEWithLogitsLoss()(logits, torch.rand(2, 10)).backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert model.attention_score.weight.grad.abs().sum() > 0


def test_chunked_encoder_matches_whole_batch_and_tta():
    model = build_model("resnet18", dropout=0).eval()
    images = torch.randn(5, 3, 64, 64)
    groups = torch.tensor([0, 0, 1, 1, 1])
    with torch.no_grad():
        plain = model(images, groups, 2)
        chunked = forward_studies(model, images, groups, 2, 2)
        augmented = forward_studies(model, images, groups, 2, 2, True)
        expected = (plain + model(images.flip(-1), groups, 2)) / 2
    assert torch.allclose(plain, chunked, atol=1e-5)
    assert torch.allclose(augmented, expected, atol=1e-5)


def test_checkpoint_reloads_without_external_download(tmp_path):
    model = build_model("resnet18", dropout=0).eval()
    path = tmp_path / "best.pth"
    payload = checkpoint_payload(model, {"img_size": 64, "resize_mode": "letterbox", "normalization": "gray"}, {})
    torch.save(payload, path)
    rebuilt = build_model_from_ckpt(load_checkpoint(path)).eval()
    features = torch.randn(3, 256)
    assert torch.equal(model.pool_features(features), rebuilt.pool_features(features))
    payload["classes"] = list(reversed(CLASS_NAMES))
    with pytest.raises(ValueError, match="顺序"):
        build_model_from_ckpt(payload)


def test_official_submission_has_four_columns_complete_probabilities_and_ids():
    keys = [("00001", "0000001"), ("00002", "0000002")]
    probs = np.linspace(0.01, 0.99, 20).reshape(2, 10)
    frame = make_submission(keys, probs, "all")
    assert list(frame.columns) == ["Subject_id", "Study_id", "Predict_class", "Probability"]
    assert len(frame) == 20 and frame.Study_id.iloc[0] == "0000001"
    assert frame.Predict_class.tolist() == list(range(1, 11)) * 2
    assert np.array_equal(frame.Probability.to_numpy().reshape(2, 10), probs)


def test_positive_export_does_not_invent_predictions():
    keys = [("01", "0001"), ("02", "0002")]
    probs = np.full((2, 10), 0.1)
    probs[0, 9] = 0.5
    frame = make_submission(keys, probs, 'positive')
    assert len(frame) == 1 and frame.Predict_class.iloc[0] == 10
    assert validate_submission(frame, keys, 'positive')["studies_without_rows"] == 1
    assert probs[1].max() == 0.1


def test_submission_rejects_duplicates_nonfinite_and_missing_all_classes():
    keys = [("01", "001")]
    with pytest.raises(ValueError):
        make_submission(keys, np.full((1, 10), np.nan))
    valid = make_submission(keys, np.full((1, 10), 0.8), "all")
    with pytest.raises(ValueError, match="重复"):
        validate_submission(pd.concat([valid, valid]), keys, "all")
    with pytest.raises(ValueError, match="全部"):
        validate_submission(valid.iloc[:-1], keys, "all")


def test_ensemble_uses_explicit_weights_without_changing_class_order():
    a, b = np.full((3, 10), 0.2), np.full((3, 10), 0.8)
    assert np.allclose(combine_probabilities([a, b], [1, 3]), 0.65)
    with pytest.raises(ValueError):
        combine_probabilities([a, b], [1, -1])


def test_macro_auc_and_fixed_threshold_f1_with_missing_class():
    y = np.zeros((4, 10))
    y[:, 0] = [0, 1, 0, 1]
    p = np.full((4, 10), 0.1)
    p[:, 0] = [0.1, 0.9, 0.2, 0.8]
    result = calculate_metrics(y, p)
    assert result["mean_auc"] == 1 and result["auc_defined_classes"] == 1
    assert result["per_class_auc"]["No Finding"] is None
    assert result["macro_f1"] == pytest.approx(0.1) and result["f1_threshold"] == 0.5


def test_ema_warmup_and_bn_buffers_follow_live_model():
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    ema = ModelEMA(model, 0.999)
    original = model[0].weight.detach().clone()
    with torch.no_grad():
        model[0].weight.add_(1)
        model[1].running_mean.fill_(4)
        model[1].num_batches_tracked.fill_(3)
    ema.update(model)
    assert torch.allclose(ema.shadow[0].weight, original + 9 / 11)
    assert torch.equal(ema.shadow[1].running_mean, model[1].running_mean)
    assert ema.shadow[1].num_batches_tracked == 3
    restored = ModelEMA(model)
    restored.load_state_dict(ema.state_dict())
    assert restored.updates == 1 and torch.equal(restored.shadow[0].weight, ema.shadow[0].weight)


def test_asl_stable_and_degenerates_to_bce():
    x = torch.tensor([[100., -100.], [1., -1.]], requires_grad=True)
    y = torch.tensor([[0., 1.], [1., 0.]])
    loss = AsymmetricLoss(gamma_neg=0, gamma_pos=0, clip=0)(x, y)
    assert torch.allclose(loss, nn.BCEWithLogitsLoss()(x, y))
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(AsymmetricLoss()(x, y))


def test_pos_weights_are_capped_and_study_based():
    y = torch.zeros(100, 10)
    y[:1, 0] = 1
    assert positive_weights(y).max() == pytest.approx(np.sqrt(10))


class ToyDataset(Dataset):
    def __init__(self):
        self.x = torch.randn(7, 3, 8, 8)
        self.y = torch.randint(0, 2, (7, 10)).float()
    def __len__(self):
        return 7
    def __getitem__(self, i):
        return self.x[i:i + 1], self.y[i], (str(i), str(i))


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 10)
    def forward(self, x, groups=None, num_studies=None):
        return self.linear(x.mean((2, 3)))


def test_accumulation_matches_full_batches_including_partial_last_window():
    torch.manual_seed(7)
    ds = ToyDataset()
    loader = DataLoader(ds, batch_size=3, collate_fn=collate_studies)
    model, reference = ToyModel(), ToyModel()
    reference.load_state_dict(model.state_dict())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    criterion = nn.BCEWithLogitsLoss()
    args = SimpleNamespace(no_amp=True, batch_size=3, accum_steps=2, grad_clip=1e6)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    loss, updates = train_epoch(model, loader, criterion, optimizer, scaler, scheduler, None, torch.device("cpu"), args)
    for start, end in ((0, 6), (6, 7)):
        ref_optimizer.zero_grad()
        criterion(reference(ds.x[start:end]), ds.y[start:end]).backward()
        ref_optimizer.step()
    assert updates == 2 and np.isfinite(loss)
    for actual, expected in zip(model.parameters(), reference.parameters()):
        assert torch.allclose(actual, expected, atol=1e-7)


def test_rng_roundtrip():
    state = capture_rng()
    a, b = torch.rand(3), np.random.rand(3)
    restore_rng(state)
    assert torch.equal(torch.rand(3), a) and np.array_equal(np.random.rand(3), b)


def test_letterbox_preserves_anatomy_and_shape():
    source = Image.fromarray(np.full((80, 40, 3), 200, np.uint8))
    image = np.asarray(LetterBox(64)(source))
    assert image.shape == (64, 64, 3)
    assert image[:, :16].max() == 0 and image[:, 16:48].min() == 200
    assert build_transforms(64)(source).shape == (3, 64, 64)


def test_training_defaults_are_compliant_and_cli_overrides_config(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"arch":"densenet121","img_size":224}', encoding="utf-8")
    args = parse_args(["--config", str(config), "--img-size", "320"])
    assert args.arch == "densenet121" and args.img_size == 320 and not args.pretrained
    assert args.pooling == "attention" and args.lr == 8e-4


@pytest.mark.parametrize("loss,detach", [("bce", False), ("asl", True)])
def test_resume_matches_uninterrupted_training(tmp_path, monkeypatch, loss, detach):
    import importlib
    import logging
    training = importlib.import_module("src.train")
    from scripts.make_synthetic import make_dataset
    from scripts.prepare_data import main as prepare
    raw, manifest = tmp_path / "raw", tmp_path / "manifest"
    root = make_dataset(raw, n_train=20, n_val=10, n_test=2)
    prepare(["--images", str(root), "--train-csv", str(raw / "train.csv"),
             "--val-csv", str(raw / "val.csv"), "--test-csv", str(raw / "test.csv"), "--out", str(manifest)])
    common = ["--train-csv", str(manifest / "train.csv"), "--val-csv", str(manifest / "val.csv"),
              "--arch", "resnet18", "--img-size", "64", "--batch-size", "4", "--accum-steps", "2",
              "--epochs", "2", "--warmup-epochs", "0.5", "--device", "cpu", "--seed", "19",
              "--loss", loss]
    if detach:
        common.extend(["--asl-detach-focal-weight", "--spatial-pooling", "lse", "--lse-gamma", "2"])
    reference, interrupted = tmp_path / "reference", tmp_path / "interrupted"
    if detach:
        with pytest.raises(ValueError,match='Initial model'):
            training.main([*common,'--out',str(tmp_path/'wrong_initial'),'--expected-initial-state','a'*64])
        assert not (tmp_path/'wrong_initial/config.json').exists()
    training.main([*common, "--out", str(reference)])
    real_save = training._atomic_save
    class Interrupted(Exception):
        pass
    def save_then_interrupt(state, path):
        if Path(path).name == "last.pth" and not detach:
            # An old v1.1 checkpoint lacks these keys and must still resume.
            state["training"].pop("asl_gamma_pos", None)
            state["training"].pop("asl_detach_focal_weight", None)
            state["training"].pop("spatial_pooling", None)
            state["training"].pop("lse_gamma", None)
            state["training"].pop("dataset_fingerprints", None)
        real_save(state, path)
        if Path(path).name == "last.pth" and state["epoch"] == 0:
            raise Interrupted()
    from pathlib import Path
    monkeypatch.setattr(training, "_atomic_save", save_then_interrupt)
    try:
        with pytest.raises(Interrupted):
            training.main([*common, "--out", str(interrupted)])
        monkeypatch.setattr(training, "_atomic_save", real_save)
        if detach:
            original_config = (interrupted / "config.json").read_bytes()
            with pytest.raises(ValueError,match='amp_dtype'):
                training.main([*common,'--out',str(interrupted),'--resume',str(interrupted/'last.pth'),
                               '--amp-dtype','bfloat16'])
            with pytest.raises(ValueError, match="asl_gamma_pos"):
                training.main([*common, "--out", str(interrupted), "--resume",
                               str(interrupted / "last.pth"), "--asl-gamma-pos", "1"])
            validation_file = manifest / "val.csv"
            original_data = validation_file.read_bytes()
            validation_file.write_bytes(original_data + b"\n")
            try:
                with pytest.raises(ValueError, match="数据清单"):
                    training.main([*common, "--out", str(interrupted), "--resume",
                                   str(interrupted / "last.pth")])
            finally:
                validation_file.write_bytes(original_data)
            assert (interrupted / "config.json").read_bytes() == original_config
        training.main([*common, "--out", str(interrupted), "--resume", str(interrupted / "last.pth")])
        actual, expected = load_checkpoint(interrupted / "last.pth"), load_checkpoint(reference / "last.pth")
        for name, tensor in expected["state_dict"].items():
            assert torch.equal(actual["state_dict"][name], tensor), name
        assert actual["ema_state"]["updates"] == expected["ema_state"]["updates"]
        assert actual["scheduler"] == expected["scheduler"]
        assert actual["best_score"] == expected["best_score"]
        if detach:
            boundary=tmp_path/'epoch_boundary'
            training.main([*common,'--out',str(boundary),'--stop-after-epoch','1'])
            import json
            assert json.loads((boundary/'progress.json').read_text())['status']=='epoch_boundary'
            training.main([*common,'--out',str(boundary),'--resume',str(boundary/'last.pth'),
                           '--stop-after-epoch','2'])
            resumed=load_checkpoint(boundary/'last.pth')
            for name,tensor in expected['state_dict'].items():assert torch.equal(tensor,resumed['state_dict'][name])
            assert resumed['scheduler']==expected['scheduler']
    finally:
        logger = logging.getLogger("chestxray")
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
