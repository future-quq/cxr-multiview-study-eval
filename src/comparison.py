"""Align study predictions and compare fixed models with paired patient resampling."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .labels import CLASS_NAMES
from .metrics import calculate_metrics

KEY_COLUMNS = ["Subject_id", "Study_id"]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def align_probabilities(path, studies):
    frame = pd.read_csv(path, dtype={name: str for name in KEY_COLUMNS}, keep_default_na=False)
    missing = set(KEY_COLUMNS + CLASS_NAMES) - set(frame.columns)
    if missing:
        raise ValueError(f"预测文件缺少列: {sorted(missing)}；请使用 val_probabilities.csv")
    if frame[KEY_COLUMNS].apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError("预测文件含空患者/检查编号")
    if frame.duplicated(KEY_COLUMNS).any():
        raise ValueError("预测文件含重复检查")
    expected = pd.MultiIndex.from_frame(studies[KEY_COLUMNS])
    actual = pd.MultiIndex.from_frame(frame[KEY_COLUMNS])
    if expected.has_duplicates:
        raise ValueError("标签表含重复检查，请先按检查汇总标签")
    absent, extra = expected.difference(actual), actual.difference(expected)
    if len(absent) or len(extra):
        raise ValueError(f"预测与标签检查不一致：缺失 {len(absent)}，多出 {len(extra)}")
    aligned = frame.set_index(KEY_COLUMNS).reindex(expected)
    try:
        probabilities = aligned[CLASS_NAMES].to_numpy(np.float64)
    except (ValueError, TypeError) as error:
        raise ValueError("预测概率不能解析为数值") from error
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("预测概率必须有限且位于 [0,1]")
    return probabilities


def patient_bootstrap_weights(patient_ids, rng):
    patients, inverse = np.unique(np.asarray(patient_ids, dtype=str), return_inverse=True)
    draws = rng.integers(0, len(patients), size=len(patients))
    return np.bincount(draws, minlength=len(patients))[inverse].astype(np.float64)


def paired_patient_bootstrap(targets, reference, candidate, patient_ids,
                             repetitions=1000, confidence=0.95, seed=42):
    y, ref, cand = np.asarray(targets), np.asarray(reference), np.asarray(candidate)
    calculate_metrics(y, ref)
    calculate_metrics(y, cand)
    identities = np.asarray(patient_ids)
    if identities.shape != (len(y),) or pd.isna(identities).any() or any(not str(x).strip() for x in identities):
        raise ValueError("每次检查必须有非空患者编号")
    if repetitions < 0 or not 0 < confidence < 1:
        raise ValueError("bootstrap次数不能为负，confidence必须位于 (0,1)")
    eligible = np.flatnonzero(y.min(0) != y.max(0))
    if not len(eligible):
        raise ValueError("没有同时含正负标签的类别，无法比较AUC")
    count = len(np.unique(identities.astype(str)))
    result = {"method": "paired patient cluster bootstrap, percentile",
              "patients": count, "requested_replicates": repetitions,
              "valid_replicates": 0, "invalid_replicates": 0,
              "confidence_level": confidence, "seed": seed,
              "fixed_auc_classes": [CLASS_NAMES[i] for i in eligible],
              "missing_label_replicates": {CLASS_NAMES[i]: 0 for i in eligible},
              "delta_percentile_interval": None, "interval_conditional_on_defined_auc": False,
              "replicate_deltas": [], "status": "disabled" if not repetitions else "insufficient_patients"}
    if not repetitions or count < 2:
        return result
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        weights = patient_bootstrap_weights(identities, rng)
        positives = (weights[:, None] * y[:, eligible]).sum(0)
        undefined = (positives == 0) | (positives == weights.sum())
        if undefined.any():
            result["invalid_replicates"] += 1
            for i in eligible[undefined]:
                result["missing_label_replicates"][CLASS_NAMES[i]] += 1
            continue
        # Equivalent to copying all studies of each selected patient. Both
        # models receive exactly the same weights and fixed class denominator.
        scores = [np.mean([roc_auc_score(y[:, i], p[:, i], sample_weight=weights)
                           for i in eligible]) for p in (ref, cand)]
        result["replicate_deltas"].append(float(scores[1] - scores[0]))
    result["valid_replicates"] = len(result["replicate_deltas"])
    result["interval_conditional_on_defined_auc"] = result["invalid_replicates"] > 0
    # 100 valid draws is a minimum numerical reporting rule, not a guarantee
    # of statistical accuracy. Use the default 1000 for an exploratory range.
    if result["valid_replicates"] >= 100:
        tail = (1 - confidence) / 2
        result["delta_percentile_interval"] = np.quantile(
            result["replicate_deltas"], [tail, 1 - tail]).tolist()
        result["status"] = "conditional_interval" if result["invalid_replicates"] else "ok"
    else:
        result["status"] = "insufficient_valid_replicates"
    return result


def load_run(run, studies):
    run = Path(run)
    path = run / "val_probabilities.csv"
    probabilities = align_probabilities(path, studies)
    config = json.loads((run / "config.json").read_text(encoding="utf-8")) if (run / "config.json").exists() else {}
    canonical_labels = studies[KEY_COLUMNS + CLASS_NAMES].to_csv(index=False).encode("utf-8")
    history = json.loads((run / "history.json").read_text(encoding="utf-8")) if (run / "history.json").exists() else []
    cached = json.loads((run / "val_metrics.json").read_text(encoding="utf-8")) if (run / "val_metrics.json").exists() else None
    metrics = calculate_metrics(studies[CLASS_NAMES].to_numpy(), probabilities)
    if cached is not None:
        for name, score in metrics["per_class_auc"].items():
            prior = cached["per_class_auc"].get(name)
            if (score is None) != (prior is None) or (score is not None and abs(score - prior) > 1e-6):
                raise ValueError(f"{run} 的概率/当前标签与缓存验证AUC不一致，请先复评")
    performance = {"completed_epochs": len(history)}
    for key in ("train_seconds", "validation_seconds"):
        values = [row[key] for row in history if key in row]
        performance[key + "_total"] = float(sum(values)) if len(values) == len(history) and values else None
    for key in ("peak_cuda_allocated_mib", "peak_cuda_reserved_mib"):
        values = [row[key] for row in history if key in row]
        performance[key] = float(max(values)) if values else None
    files = {"probabilities_sha256": file_sha256(path)}
    if (run / "config.json").exists():
        files["config_sha256"] = file_sha256(run / "config.json")
    return probabilities, {"run": str(run), "config": config, "metrics": metrics,
                           "performance": performance, "files": files,
                           "aligned_labels_sha256": hashlib.sha256(canonical_labels).hexdigest(),
                           "cached_metrics_checked": cached is not None}
