import json

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from src.comparison import align_probabilities, patient_bootstrap_weights, paired_patient_bootstrap, load_run
from src.io_utils import checkpoint_payload
from src.labels import CLASS_NAMES
from src.metrics import calculate_metrics
from src.model import build_model, build_model_from_ckpt
from src.spatial_pool import LogMeanExpPool


def test_lse_mean_max_bounds_constant_and_gamma_limits():
    x = torch.tensor([[[[-1., 0., 1., 2.]]]], dtype=torch.float64)
    outputs = [LogMeanExpPool(g)(x).item() for g in (1e-5, 1., 10., 1000.)]
    assert outputs == sorted(outputs)
    assert x.mean().item() <= outputs[0] <= outputs[-1] <= x.max().item()
    assert abs(outputs[0] - x.mean().item()) < 1e-4
    assert abs(outputs[-1] - x.max().item()) < 0.002
    constant = torch.full((2, 3, 4, 5), 17.)
    assert torch.equal(LogMeanExpPool()(constant), torch.full((2, 3, 1, 1), 17.))


def test_lse_gradient_is_spatial_softmax_and_matches_reference_formula():
    x = torch.randn(2, 3, 2, 3, dtype=torch.float64, requires_grad=True)
    gamma = 2.3
    result = LogMeanExpPool(gamma)(x)
    values = x.detach().numpy()
    maximum = values.max(axis=(-2, -1), keepdims=True)
    reference = maximum + np.log(np.exp(gamma * (values - maximum)).mean(axis=(-2, -1), keepdims=True)) / gamma
    assert np.allclose(result.detach().numpy(), reference, atol=1e-12)
    result.sum().backward()
    assert torch.allclose(x.grad, (gamma * x.detach().flatten(2)).softmax(-1).reshape_as(x), atol=1e-12)
    assert torch.autograd.gradcheck(LogMeanExpPool(gamma), (x,), fast_mode=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_lse_amp_range_stays_finite(dtype):
    x = torch.tensor([[[[1000., -1000.], [0., 998.]]]], dtype=dtype, requires_grad=True)
    value = LogMeanExpPool(5)(x)
    value.sum().backward()
    assert value.dtype == torch.float32
    assert torch.isfinite(value).all() and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("gamma", [0, -1, float("nan"), float("inf")])
def test_lse_rejects_invalid_gamma(gamma):
    with pytest.raises(ValueError):
        LogMeanExpPool(gamma)


def test_spatial_spec_roundtrip_and_old_checkpoint_compatibility():
    images, groups = torch.randn(3, 3, 64, 64), torch.tensor([0, 0, 1])
    for spatial in ("avg", "max", "lse"):
        model = build_model("resnet18", dropout=0, spatial_pooling=spatial).eval()
        state = checkpoint_payload(model, {}, {}, {}, 0)
        restored = build_model_from_ckpt(state).eval()
        with torch.no_grad():
            assert torch.equal(model(images, groups, 2), restored(images, groups, 2))
        if spatial == "avg":
            state["model"].pop("spatial_pooling")
            state["model"].pop("lse_gamma")
            old = build_model_from_ckpt(state).eval()
            with torch.no_grad():
                assert torch.equal(old(images, groups, 2), model(images, groups, 2))
    avg = build_model("resnet18")
    lse = build_model("resnet18", spatial_pooling="lse")
    assert sum(p.numel() for p in avg.parameters()) == sum(p.numel() for p in lse.parameters())


def fixture_table():
    y = ((np.arange(6)[:, None] + np.arange(10)[None, :]) % 2).astype(float)
    frame = pd.DataFrame(y, columns=CLASS_NAMES)
    frame.insert(0, "Study_id", [f"00{i}" for i in range(6)])
    frame.insert(0, "Subject_id", ["001", "001", "002", "002", "003", "003"])
    return frame, y


def write_probabilities(path, frame, probabilities):
    output = frame[["Subject_id", "Study_id"]].copy()
    output[CLASS_NAMES] = probabilities
    output.to_csv(path, index=False)


def test_predictions_align_by_keys_preserving_leading_zeros(tmp_path):
    frame, y = fixture_table()
    path = tmp_path / "p.csv"
    write_probabilities(path, frame.iloc[::-1], (0.1 + 0.8 * y)[::-1])
    assert np.allclose(align_probabilities(path, frame), 0.1 + 0.8 * y)


@pytest.mark.parametrize("problem", ["duplicate", "missing", "extra"])
def test_prediction_keys_must_match_exactly(tmp_path, problem):
    frame, y = fixture_table()
    path = tmp_path / "p.csv"
    if problem == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif problem == "missing":
        frame = frame.iloc[:-1]
    else:
        frame = frame.copy()
        frame.loc[0, "Study_id"] = "999"
    write_probabilities(path, frame, frame[CLASS_NAMES].to_numpy())
    with pytest.raises(ValueError):
        align_probabilities(path, fixture_table()[0])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_comparison_probabilities_are_rejected(tmp_path, bad):
    frame, y = fixture_table()
    y[0, 0] = bad
    path = tmp_path / "p.csv"
    write_probabilities(path, frame, y)
    with pytest.raises(ValueError):
        align_probabilities(path, frame)


def test_cluster_weights_and_weighted_auc_equal_literal_patient_replication():
    frame, y = fixture_table()
    weights = patient_bootstrap_weights(frame.Subject_id, np.random.default_rng(41))
    assert weights[0] == weights[1] and weights[2] == weights[3] and weights[4] == weights[5]
    assert weights.sum() == len(frame)
    scores = np.array([0.2, 0.2, 0.5, 0.8, 0.5, 0.9])
    indices = np.repeat(np.arange(len(y)), weights.astype(int))
    assert roc_auc_score(y[:, 0], scores, sample_weight=weights) == pytest.approx(
        roc_auc_score(y[indices, 0], scores[indices]))


def test_pairing_fixed_class_set_and_deterministic_resampling():
    frame, y = fixture_table()
    ref, cand = 0.1 + 0.8 * y, 0.9 - 0.8 * y
    first = paired_patient_bootstrap(y, ref, cand, frame.Subject_id, repetitions=120, seed=8)
    second = paired_patient_bootstrap(y, ref, cand, frame.Subject_id, repetitions=120, seed=8)
    assert first == second
    assert first["valid_replicates"] == 120 and first["invalid_replicates"] == 0
    assert first["delta_percentile_interval"] == [-1., -1.]


def test_rare_class_invalid_replicates_are_exposed_without_changing_denominator():
    y = np.zeros((4, 10))
    y[0, 0] = 1
    result = paired_patient_bootstrap(y, 0.1 + 0.8 * y, 0.9 - 0.8 * y,
                                     ["1", "2", "3", "4"], repetitions=200, seed=3)
    assert result["fixed_auc_classes"] == CLASS_NAMES[:1]
    assert result["valid_replicates"] + result["invalid_replicates"] == 200
    assert result["invalid_replicates"] > 0
    assert result["interval_conditional_on_defined_auc"]
    assert result["missing_label_replicates"][CLASS_NAMES[0]] == result["invalid_replicates"]
    assert set(result["replicate_deltas"]) == {-1.}


def test_single_patient_does_not_produce_false_precision():
    frame, y = fixture_table()
    result = paired_patient_bootstrap(y, y, y, ["only"] * len(y), repetitions=100)
    assert result["status"] == "insufficient_patients" and result["delta_percentile_interval"] is None


def test_comparison_cli_exports_metrics_and_detects_stale_cache(tmp_path):
    from scripts.compare_runs import main
    frame, y = fixture_table()
    manifest = frame.copy()
    manifest.insert(0, "image", [f"{i}.png" for i in range(len(y))])
    labels = tmp_path / "val.csv"
    manifest.to_csv(labels, index=False)
    runs = [tmp_path / "ref", tmp_path / "candidate"]
    for run, p in zip(runs, [0.1 + 0.8 * y, 0.9 - 0.8 * y]):
        run.mkdir()
        write_probabilities(run / "val_probabilities.csv", frame, p)
        (run / "config.json").write_text(json.dumps({"arch": "resnet18", "out": str(run)}))
        (run / "val_metrics.json").write_text(json.dumps(calculate_metrics(y, p)))
    report = main(["--reference", str(runs[0]), "--candidate", str(runs[1]), "--val-csv", str(labels),
                   "--bootstrap", "0", "--out", str(tmp_path / "comparison")])
    assert report["delta_macro_auc"] == -1 and report["config_differences"] == {}
    assert len(pd.read_csv(tmp_path / "comparison/per_class.csv")) == 10
    write_probabilities(runs[0] / "val_probabilities.csv", frame, 0.9 - 0.8 * y)
    with pytest.raises(ValueError, match="缓存验证AUC"):
        load_run(runs[0], frame)
