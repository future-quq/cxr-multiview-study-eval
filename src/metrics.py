"""Study-level official metrics. Undefined AUCs are exposed, never scored as zero."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from .labels import CLASS_NAMES


def calculate_metrics(targets, probabilities, threshold=0.5):
    y, p = np.asarray(targets), np.asarray(probabilities)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 10 or not len(y):
        raise ValueError("指标需要相同形状的 N×10 标签与概率")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("概率必须有限且位于 [0,1]")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("评估标签必须为 0/1")
    auc, ap = {}, {}
    for i, name in enumerate(CLASS_NAMES):
        eligible = len(np.unique(y[:, i])) == 2
        auc[name] = float(roc_auc_score(y[:, i], p[:, i])) if eligible else None
        ap[name] = float(average_precision_score(y[:, i], p[:, i])) if eligible else None
    values = [v for v in auc.values() if v is not None]
    pr_values = [v for v in ap.values() if v is not None]
    return {"mean_auc": float(np.mean(values)) if values else None,
            "mean_ap": float(np.mean(pr_values)) if pr_values else None,
            "macro_f1": float(f1_score(y, p >= threshold, average="macro", zero_division=0)),
            "micro_f1": float(f1_score(y, p >= threshold, average="micro", zero_division=0)),
            "f1_threshold": float(threshold), "per_class_auc": auc, "per_class_ap": ap,
            "auc_defined_classes": len(values), "studies": len(y)}
