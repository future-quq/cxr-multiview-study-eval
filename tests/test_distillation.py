"""Independent mathematics and cache-safety checks; no teacher download needed."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import load_manifest
from src.distillation import DistillationLoss, TeacherTargets, sha256_file
from src.labels import CLASS_NAMES, CLASS_IDS, ID_COLUMNS
from src.train import parse_args


@pytest.mark.parametrize("temperature", [0.7, 1.0, 2.5, 8.0])
def test_loss_and_gradient_match_independent_numpy_bernoulli_formula(temperature):
    generator = np.random.default_rng(817)
    values = generator.normal(size=(3, 10))
    teacher_values = generator.normal(size=(3, 10))
    labels = generator.integers(0, 2, size=(3, 10)).astype(float)
    alpha = 0.37
    x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor(teacher_values, dtype=torch.float64, requires_grad=True)
    loss = DistillationLoss(torch.nn.BCEWithLogitsLoss(), alpha, temperature)(
        x, torch.tensor(labels, dtype=torch.float64), teacher)
    q = 1 / (1 + np.exp(-teacher_values / temperature))
    supervised = np.mean(np.logaddexp(0, values) - labels * values)
    soft = np.mean(np.logaddexp(0, values / temperature) - q * values / temperature)
    expected = (1-alpha) * supervised + alpha * temperature**2 * soft
    np.testing.assert_allclose(loss.detach().numpy(), expected, rtol=1e-13, atol=1e-13)
    loss.backward()
    expected_gradient = ((1-alpha) * (1 / (1 + np.exp(-values)) - labels)
                         + alpha * temperature * (1 / (1 + np.exp(-values / temperature)) - q)) / values.size
    np.testing.assert_allclose(x.grad.numpy(), expected_gradient, rtol=1e-12, atol=1e-13)
    assert teacher.grad is None


def test_alpha_zero_exact_loss_and_gradient_with_weighted_supervision():
    logits = torch.linspace(-3, 3, 20, dtype=torch.float64).reshape(2, 10).requires_grad_()
    labels = (logits.detach() > 0).double()
    supervised = torch.nn.BCEWithLogitsLoss(pos_weight=torch.arange(1, 11, dtype=torch.float64))
    original = supervised(logits, labels)
    original_gradient, = torch.autograd.grad(original, logits)
    # Bad teacher shapes/NaNs must not matter to alpha=0's original path.
    distill = DistillationLoss(supervised, alpha=0, temperature=2)
    result = distill(logits, labels, torch.tensor(float("nan")))
    result_gradient, = torch.autograd.grad(result, logits)
    assert torch.equal(result, original)
    assert torch.equal(result_gradient, original_gradient)
    assert torch.equal(distill(logits, labels), original)


def test_multiple_positive_teacher_labels_are_not_softmax_normalized():
    logits = torch.zeros((1, 10), requires_grad=True)
    teacher = torch.full_like(logits, 6, requires_grad=True)
    loss = DistillationLoss(torch.nn.BCEWithLogitsLoss(), alpha=0.99)(
        logits, torch.zeros_like(logits), teacher)
    loss.backward()
    assert (logits.grad < 0).all()  # Every independent disease score is pushed upward.
    assert teacher.grad is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_extreme_logits_have_finite_loss_and_gradient(dtype):
    logits = torch.tensor([[-1000, 1000] * 5], dtype=dtype, requires_grad=True)
    teacher = -logits.detach().clone().requires_grad_()
    labels = torch.tensor([[1, 0] * 5], dtype=torch.float32)
    loss = DistillationLoss(torch.nn.BCEWithLogitsLoss(), 0.4, 2)(logits, labels, teacher)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_cpu_bfloat16_autocast_path_preserves_finite_backward():
    layer = torch.nn.Linear(7, 10)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = layer(torch.randn(2, 7))
        loss = DistillationLoss(torch.nn.BCEWithLogitsLoss(), 0.3, 2)(
            logits, torch.zeros(2, 10), torch.ones(2, 10))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(layer.weight.grad).all()


@pytest.mark.parametrize("alpha", [-0.01, 1.0, 1.1, float("inf"), float("nan")])
def test_invalid_alpha_rejected(alpha):
    with pytest.raises(ValueError):
        DistillationLoss(torch.nn.BCEWithLogitsLoss(), alpha, 2)


@pytest.mark.parametrize("temperature", [0, -1, float("inf"), float("nan"), 1e200, 5e-324])
def test_invalid_or_unrepresentable_temperature_rejected(temperature):
    with pytest.raises(ValueError):
        DistillationLoss(torch.nn.BCEWithLogitsLoss(), 0.3, temperature)


@pytest.mark.parametrize("bad_teacher", [None, torch.zeros(2, 9), torch.full((2, 10), float("nan")),
                                        torch.full((2, 10), float("inf"))])
def test_missing_wrong_shape_and_nonfinite_teacher_rejected(bad_teacher):
    with pytest.raises(ValueError):
        DistillationLoss(torch.nn.BCEWithLogitsLoss(), 0.3, 2)(torch.zeros(2, 10), torch.zeros(2, 10), bad_teacher)


@pytest.fixture
def cache_files(tmp_path):
    keys = [("0001", "00002"), ("1", "2"), ("0001", "00003")]
    manifest = pd.DataFrame({"Subject_id": [x[0] for x in keys], "Study_id": [x[1] for x in keys],
                             "image": [f"image{i}.png" for i in range(3)]})
    for i, name in enumerate(CLASS_NAMES):
        manifest[name] = [(j+i) % 2 for j in range(3)]
    manifest_path = tmp_path / "train.csv"
    manifest.to_csv(manifest_path, index=False)
    # Deliberately reverse CSV row order; lexical IDs must remain exact.
    logits = np.arange(30, dtype=np.float32).reshape(3, 10) / 4 - 2
    table = pd.DataFrame({col: [key[i] for key in reversed(keys)] for i, col in enumerate(ID_COLUMNS)})
    for i, name in enumerate(CLASS_NAMES):
        table[name] = logits[::-1, i]
    csv_path = tmp_path / "targets.csv"
    metadata_path = csv_path.with_suffix(".json")
    metadata = {"format_version": 1, "scope": "train_only", "target_type": "logits",
                "classes": CLASS_NAMES.copy(), "class_ids": CLASS_IDS.copy(),
                "train_manifest_sha256": sha256_file(manifest_path), "targets_sha256": "",
                "teacher": {"source": "unit_test_classifier", "weights_sha256": "a" * 64},
                "view_policy": "all_manifest_images", "augmentation": "deterministic_eval",
                "preprocess": {"img_size": 448, "normalization": "teacher_native"}, "studies": 3}
    student_preprocess = {"img_size": 320, "resize_mode": "letterbox", "normalization": "gray"}

    def write():
        table.to_csv(csv_path, index=False)
        metadata["targets_sha256"] = sha256_file(csv_path)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    def load():
        return TeacherTargets.load(csv_path, manifest_path, load_manifest(manifest_path), student_preprocess)

    write()
    return dict(keys=keys, logits=logits, table=table, metadata=metadata, csv=csv_path,
                metadata_path=metadata_path, manifest=manifest_path, write=write, load=load,
                student_preprocess=student_preprocess)


def test_cache_exact_leading_zero_ids_and_reordered_row_alignment(cache_files):
    cache = cache_files["load"]()
    batch = cache.batch(cache_files["keys"], torch.device("cpu"))
    np.testing.assert_array_equal(batch.numpy(), cache_files["logits"])
    assert cache.index[("0001", "00002")] != cache.index[("1", "2")]
    fingerprint = cache.fingerprint()
    assert fingerprint["teacher_preprocess"]["img_size"] == 448
    assert fingerprint["student_preprocess"]["img_size"] == 320
    assert fingerprint["student_preprocess"] == cache_files["student_preprocess"]
    with pytest.raises(ValueError, match="缺少"):
        cache.batch([("1", "00002")], torch.device("cpu"))


@pytest.mark.parametrize("field,value", [
    ("format_version", 99), ("scope", "validation"), ("target_type", "probabilities"),
    ("classes", CLASS_NAMES[::-1]), ("class_ids", CLASS_IDS[::-1]),
    ("view_policy", "random_subset"), ("augmentation", "random_crop"),
    ("train_manifest_sha256", "b"*64), ("targets_sha256", "c"*64), ("studies", 4),
    ("preprocess", {}), ("preprocess", None),
    ("teacher", {"source": "", "weights_sha256": "a"*64}),
    ("teacher", {"source": "model", "weights_sha256": "not-a-sha"}),
])
def test_cache_rejects_wrong_scope_class_order_input_policy_and_provenance(cache_files, field, value):
    cache_files["metadata"][field] = value
    cache_files["metadata_path"].write_text(json.dumps(cache_files["metadata"]), encoding="utf-8")
    with pytest.raises(ValueError):
        cache_files["load"]()


@pytest.mark.parametrize("mode", ["duplicate", "missing", "extra", "stripped_zero", "empty_id", "whitespace"])
def test_cache_rejects_invalid_key_coverage_after_hash_recomputed(cache_files, mode):
    table = cache_files["table"]
    if mode == "duplicate":
        table.loc[1, ID_COLUMNS] = table.loc[0, ID_COLUMNS].to_numpy()
    elif mode == "missing":
        table.drop(index=1, inplace=True)
    elif mode == "extra":
        row = table.iloc[0].copy()
        row["Study_id"] = "external"
        table.loc[len(table)] = row
    elif mode == "stripped_zero":
        table.loc[0, "Study_id"] = "3"
    elif mode == "empty_id":
        table.loc[0, "Subject_id"] = ""
    else:
        table.loc[0, "Subject_id"] = " 0001"
    cache_files["write"]()
    with pytest.raises(ValueError):
        cache_files["load"]()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), "not_numeric", ""])
def test_cache_rejects_nonfinite_or_invalid_logits_even_with_current_hash(cache_files, value):
    table = cache_files["table"]
    table[CLASS_NAMES[0]] = table[CLASS_NAMES[0]].astype(object)
    table.loc[0, CLASS_NAMES[0]] = value
    cache_files["write"]()
    with pytest.raises(ValueError):
        cache_files["load"]()


def test_cache_rejects_wrong_csv_class_column_order(cache_files):
    table = cache_files["table"]
    table[[*ID_COLUMNS, *CLASS_NAMES[::-1]]].to_csv(cache_files["csv"], index=False)
    cache_files["metadata"]["targets_sha256"] = sha256_file(cache_files["csv"])
    cache_files["metadata_path"].write_text(json.dumps(cache_files["metadata"]), encoding="utf-8")
    with pytest.raises(ValueError, match="顺序"):
        cache_files["load"]()


def test_cache_rejects_bytes_changed_without_updated_csv_hash(cache_files):
    with cache_files["csv"].open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="targets_sha256"):
        cache_files["load"]()


def test_cache_rejects_current_manifest_changed_even_when_semantically_same(cache_files):
    with cache_files["manifest"].open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="train_manifest_sha256"):
        cache_files["load"]()


def test_metadata_byte_change_changes_resume_fingerprint(cache_files):
    original = cache_files["load"]().fingerprint()
    # Harmless formatting is loadable, but still changes the resume fingerprint.
    cache_files["metadata_path"].write_text(json.dumps(cache_files["metadata"], indent=2), encoding="utf-8")
    altered = cache_files["load"]().fingerprint()
    assert altered["targets_sha256"] == original["targets_sha256"]
    assert altered["metadata_sha256"] != original["metadata_sha256"]


@pytest.mark.parametrize("payload", ["[]", '{"preprocess": {"value": NaN}}'])
def test_nonobject_or_nonfinite_metadata_rejected(cache_files, payload):
    cache_files["metadata_path"].write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        cache_files["load"]()


def test_cli_default_preserved_and_deterministic_control_available():
    baseline = parse_args([])
    assert baseline.distill_alpha == 0 and not baseline.deterministic_training
    assert not baseline.distill_cache
    control = parse_args(["--deterministic-training"])
    assert control.distill_alpha == 0 and control.deterministic_training
    kd = parse_args(["--distill-alpha", "0.3", "--distill-cache", "targets.csv"])
    assert kd.deterministic_training


@pytest.mark.parametrize("arguments", [
    ["--distill-alpha", "0.3"],
    ["--distill-alpha", "0.3", "--distill-cache", "x.csv", "--hflip", "0.5"],
    ["--deterministic-training", "--hflip", "0.5"],
    ["--distill-temperature", "nan"], ["--distill-alpha", "1"],
])
def test_cli_rejects_unsafe_distillation_and_input_options(arguments):
    with pytest.raises(SystemExit):
        parse_args(arguments)
