"""Strict offline study logits and independent-Bernoulli knowledge distillation.

The cache contains classifier logits, never a language model's textual confidence.
Study targets are valid only for the exact training manifest and deterministic,
all-view input policy recorded in metadata. Image bytes are not fingerprinted.
"""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .data import study_table
from .labels import CLASS_NAMES, CLASS_IDS, ID_COLUMNS


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_distillation_options(alpha, temperature):
    if not math.isfinite(alpha) or not 0 <= alpha < 1:
        raise ValueError("distill alpha 必须是 [0,1) 内的有限值，保留真实标签监督")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("distill temperature 必须为有限正数")
    if not math.isfinite(temperature * temperature) or not math.isfinite(1.0 / temperature):
        raise ValueError("distill temperature 过于极端，T² 或 1/T 超出数值范围")


class DistillationLoss(nn.Module):
    """(1-alpha)*label loss + alpha*T²*BCE(student/T, sigmoid(teacher/T))."""

    def __init__(self, supervised_loss, alpha=0.0, temperature=1.0):
        super().__init__()
        validate_distillation_options(alpha, temperature)
        self.supervised_loss = supervised_loss
        self.alpha, self.temperature = float(alpha), float(temperature)

    def forward(self, student_logits, labels, teacher_logits=None):
        supervised = self.supervised_loss(student_logits, labels)
        if self.alpha == 0:
            # Preserve the original loss exactly; no teacher or cache required.
            return supervised
        if teacher_logits is None or teacher_logits.shape != student_logits.shape:
            raise ValueError("蒸馏教师 logits 必须与学生 logits 形状一致")
        if student_logits.ndim != 2 or student_logits.shape[1] != len(CLASS_NAMES):
            raise ValueError("蒸馏 logits 必须为 检查数×10")
        if not torch.isfinite(teacher_logits).all():
            raise ValueError("教师 logits 含 NaN/inf")
        temperature = self.temperature
        # Float32 on AMP inputs, retaining float64 for independent gradient checks.
        squared = temperature * temperature
        dtype = (torch.float64 if student_logits.dtype == torch.float64
                 or squared > torch.finfo(torch.float32).max
                 or 1.0 / temperature > torch.finfo(torch.float32).max else torch.float32)
        teacher_scaled = teacher_logits.detach().to(dtype) / temperature
        student_scaled = student_logits.to(dtype) / temperature
        if not torch.isfinite(teacher_scaled).all() or not torch.isfinite(student_scaled).all():
            raise ValueError("温度缩放后的 logits 超出数值范围")
        targets = torch.sigmoid(teacher_scaled)
        soft = F.binary_cross_entropy_with_logits(student_scaled, targets)
        total = (1 - self.alpha) * supervised + self.alpha * soft * squared
        if not torch.isfinite(total):
            raise ValueError("蒸馏损失超出数值范围；检查 logits 和 temperature")
        return total


class TeacherTargets:
    def __init__(self, keys, logits, metadata, csv_hash, metadata_hash):
        self.logits = torch.from_numpy(np.asarray(logits, dtype=np.float32).copy())
        self.index = {key: i for i, key in enumerate(keys)}
        self.metadata = metadata
        self.csv_hash, self.metadata_hash = csv_hash, metadata_hash

    @classmethod
    def load(cls, csv_path, train_manifest_path, train_df, preprocess):
        csv_path = Path(csv_path)
        metadata_path = csv_path.with_suffix(".json")
        def reject_constant(value):
            raise ValueError(f"教师 metadata 含非有限 JSON 值: {value}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"), parse_constant=reject_constant)
        if not isinstance(metadata, dict):
            raise ValueError("教师 metadata 必须为 JSON object")
        expected = {
            "format_version": 1, "scope": "train_only", "target_type": "logits",
            "classes": CLASS_NAMES, "class_ids": CLASS_IDS,
            "view_policy": "all_manifest_images", "augmentation": "deterministic_eval",
            "train_manifest_sha256": sha256_file(train_manifest_path),
            "targets_sha256": sha256_file(csv_path),
        }
        for name, value in expected.items():
            if metadata.get(name) != value:
                raise ValueError(f"教师缓存 metadata 不匹配: {name}")
        if not isinstance(metadata.get("preprocess"), dict) or not metadata["preprocess"]:
            raise ValueError("教师缓存必须记录教师确定性预处理")
        teacher = metadata.get("teacher", {})
        if (not isinstance(teacher, dict) or not isinstance(teacher.get("source"), str)
                or not teacher["source"].strip()
                or not re.fullmatch(r"[a-f0-9]{64}", str(teacher.get("weights_sha256", "")))):
            raise ValueError("教师缓存必须记录来源和权重 SHA256")
        table = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if list(table.columns) != [*ID_COLUMNS, *CLASS_NAMES] or not len(table):
            raise ValueError("教师缓存必须按官方类别顺序保留 ID 和 10 类 logits")
        for name in ID_COLUMNS:
            if table[name].str.strip().eq("").any() or table[name].ne(table[name].str.strip()).any():
                raise ValueError("教师缓存 ID 为空或含外围空白")
        keys = list(map(tuple, table[ID_COLUMNS].to_numpy()))
        if len(set(keys)) != len(keys):
            raise ValueError("教师缓存包含重复检查 ID")
        expected_keys = set(map(tuple, study_table(train_df)[ID_COLUMNS].to_numpy()))
        got = set(keys)
        if got != expected_keys:
            raise ValueError(f"教师缓存检查 ID 不匹配: 缺失 {len(expected_keys-got)}，多余 {len(got-expected_keys)}")
        if metadata.get("studies") != len(keys):
            raise ValueError("教师缓存 metadata 检查数不匹配")
        logits = table[CLASS_NAMES].apply(pd.to_numeric, errors="raise").to_numpy(np.float32)
        if not np.isfinite(logits).all():
            raise ValueError("教师缓存 logits 含 NaN/inf 或超出 float32 范围")
        cache = cls(keys, logits, metadata, expected["targets_sha256"], sha256_file(metadata_path))
        cache.student_preprocess = dict(preprocess)
        return cache

    def batch(self, keys, device):
        try:
            indices = [self.index[tuple(key)] for key in keys]
        except KeyError as error:
            raise ValueError(f"教师缓存缺少检查 {error.args[0]}") from error
        return self.logits[indices].to(device=device, non_blocking=True)

    def fingerprint(self):
        return {"targets_sha256": self.csv_hash, "metadata_sha256": self.metadata_hash,
                "input_policy": "all_manifest_images/deterministic_eval",
                "teacher_preprocess": self.metadata["preprocess"],
                "student_preprocess": self.student_preprocess}
