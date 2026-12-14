"""Official image manifests, patient-grouped splits and packed study batches."""
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .labels import CLASS_NAMES, CLASS_ALIASES, ID_COLUMNS, class_id, column_key
from .stratify import iterative_train_val
from .image_store import ImageStore

IMAGE_ALIASES = {"image", "imagepath", "filename", "path", "imageindex", "imageid", "dicomid"}
ID_ALIASES = {"subjectid": "Subject_id", "patientid": "Subject_id", "studyid": "Study_id"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_table(path):
    # Reading identifiers as strings is essential for IDs such as 0000001.
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    mapping = {}
    for col in df.columns:
        key = column_key(col)
        if key in ID_ALIASES:
            mapping[col] = ID_ALIASES[key]
        elif key in IMAGE_ALIASES:
            mapping[col] = "image"
        elif key == "predictclass":
            mapping[col] = "Predict_class"
        elif key in CLASS_ALIASES:
            mapping[col] = CLASS_ALIASES[key]
    df = df.rename(columns=mapping)
    if df.columns.duplicated().any():
        raise ValueError(f"{path}: 多列映射到同一个字段，请只保留一套图片列/类别列")
    for col in ID_COLUMNS:
        if col not in df or df[col].str.strip().eq("").any():
            raise ValueError(f"{path}: 缺少或存在空 {col}；必须保留官方检查与患者编号")
        df[col] = df[col].str.strip()
    if len(df) == 0:
        raise ValueError(f"{path}: CSV 为空")
    return df


def _matching_id(value):
    value = str(value).strip()
    return str(int(value)) if value.isdigit() else value


def _folder_ids(path):
    subject, study = None, None
    for part in path.parts[:-1]:
        m = re.fullmatch(r"(?:subject_|patient_|p)(\d+)", part, re.IGNORECASE)
        if m:
            subject = m.group(1)
        m = re.fullmatch(r"(?:study_|s)(\d+)", part, re.IGNORECASE)
        if m:
            study = m.group(1)
    return subject, study


class ImageIndex:
    """Resolve the published subject_*/study_* tree without inventing study IDs."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.store = ImageStore(self.root)
        self.by_study, self.by_name = {}, {}
        for rel in self.store.image_names():
            path = Path(rel)
            sid, study = _folder_ids(Path(rel))
            if sid is not None and study is not None:
                key = (_matching_id(sid), _matching_id(study))
                self.by_study.setdefault(key, []).append(rel)
            for name in {path.name, path.stem}:
                self.by_name.setdefault(name.casefold(), []).append(rel)

    def resolve(self, name, subject, study):
        normalized = str(name).strip().replace("\\", "/")
        path = Path(normalized)
        if self.store.is_archive and self.store.contains(normalized):
            return normalized
        direct = path if path.is_absolute() else self.root / path
        if not self.store.is_archive and direct.is_file():
            return (direct.resolve().relative_to(self.root).as_posix()
                    if direct.resolve().is_relative_to(self.root) else str(direct.resolve()))
        candidates = self.by_name.get(path.name.casefold(), [])
        if len(candidates) > 1:
            key = (_matching_id(subject), _matching_id(study))
            candidates = [p for p in candidates if p in self.by_study.get(key, [])]
        if len(candidates) != 1:
            raise ValueError(f"无法唯一定位图片 {name!r} ({subject}/{study})；请填写相对 images 目录的完整路径")
        return candidates[0]

    def images_for_study(self, subject, study):
        key = (_matching_id(subject), _matching_id(study))
        paths = self.by_study.get(key, [])
        if not paths:
            raise FileNotFoundError(f"{subject}/{study} 没有图片；需 subject_<id>/study_<id>/ 层级，或 CSV 提供 image 列")
        return paths


def _parse_positive_ids(value):
    text = str(value).strip()
    if not text:
        raise ValueError("Predict_class 为空；正常检查请使用官方类别 10，不能猜测缺失标签")
    if text.startswith("["):
        values = json.loads(text)
        if not isinstance(values, list) or not values:
            raise ValueError(f"Predict_class 需要非空类别列表: {text!r}")
    elif column_key(text) in CLASS_ALIASES:
        values = [text]
    else:
        values = [v.strip() for v in re.split(r"[|,;]", text) if v.strip()]
    return {class_id(v) for v in values}


def prepare_manifest(csv_path, image_index, labeled=True):
    raw = read_table(csv_path)
    has_wide = all(c in raw for c in CLASS_NAMES)
    if labeled and not has_wide and "Predict_class" not in raw:
        found = [c for c in CLASS_NAMES if c in raw]
        raise ValueError(f"{csv_path}: 需要全部 10 个 0/1 标签列，或 Predict_class 长表；找到 {found}")
    if labeled and has_wide:
        for c in CLASS_NAMES:
            raw[c] = pd.to_numeric(raw[c], errors="raise")
            if not raw[c].isin([0, 1]).all():
                raise ValueError(f"{csv_path}: {c} 含缺失/不确定标签，需按官方定义处理，不能自动填成阴性")
    rows = []
    for (subject, study), group in raw.groupby(ID_COLUMNS, sort=False, dropna=False):
        target = None
        if labeled:
            if has_wide:
                vectors = group[CLASS_NAMES].to_numpy(np.float32)
                if not (vectors == vectors[0]).all():
                    raise ValueError(f"{subject}/{study}: 同次检查的 10 类标签不一致")
                target = vectors[0]
            else:
                positive = set()
                for value in group["Predict_class"]:
                    positive.update(_parse_positive_ids(value))
                target = np.array([float(i in positive) for i in range(1, 11)], np.float32)
        if "image" in group and group["image"].str.strip().ne("").all():
            paths = [image_index.resolve(n, subject, study) for n in group["image"].unique()]
        elif "image" in group and group["image"].str.strip().ne("").any():
            raise ValueError(f"{subject}/{study}: image 列部分为空，无法确定检查图片是否完整")
        else:
            paths = image_index.images_for_study(subject, study)
        for path in dict.fromkeys(paths):
            row = {"image": path, "Subject_id": subject, "Study_id": study}
            if target is not None:
                row.update(zip(CLASS_NAMES, target.tolist()))
            rows.append(row)
    out = pd.DataFrame(rows)
    validate_manifest(out, labeled=labeled)
    return out


def validate_manifest(df, labeled=True):
    needed = ["image", *ID_COLUMNS, *(CLASS_NAMES if labeled else [])]
    missing = [c for c in needed if c not in df]
    if missing or not len(df):
        raise ValueError(f"manifest 缺少字段 {missing}，或没有样本")
    if df[["image", *ID_COLUMNS]].astype(str).apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("manifest 含空图片路径/患者编号/检查编号")
    if df["image"].duplicated().any():
        raise ValueError("同一张图片出现在多个 manifest 行；请先去重并核对检查归属")
    if labeled:
        y = df[CLASS_NAMES].to_numpy(np.float32)
        if not np.isfinite(y).all() or not np.isin(y, [0, 1]).all():
            raise ValueError("标签必须是完整的 10 类 0/1；Support Devices 等元数据不属于目标类别")
        for key, group in df.groupby(ID_COLUMNS, sort=False):
            labels = group[CLASS_NAMES].to_numpy(np.float32)
            if not (labels == labels[0]).all():
                raise ValueError(f"{key}: 同次检查标签不一致")
    return df


def load_manifest(csv_path, labeled=True):
    df = read_table(csv_path)
    if "image" not in df:
        raise ValueError("请先运行 scripts/prepare_data.py，把原始数据转换为含 image 的 manifest")
    if labeled:
        for c in CLASS_NAMES:
            if c not in df:
                raise ValueError(f"缺少官方类别列 {c!r}；先运行 prepare_data.py")
            df[c] = pd.to_numeric(df[c], errors="raise").astype(np.float32)
    return validate_manifest(df, labeled)


def resolve_image_root(csv_path, override=None):
    if override:
        return str(Path(override).resolve())
    metadata = Path(csv_path).resolve().parent / "dataset.json"
    if metadata.is_file():
        return json.loads(metadata.read_text(encoding="utf-8"))["image_root"]
    raise ValueError("缺少图片目录；请传 --img-root，或先用 prepare_data.py 生成 dataset.json")


def study_table(df, labeled=True):
    cols = [*ID_COLUMNS, *(CLASS_NAMES if labeled else [])]
    return df[cols].drop_duplicates(ID_COLUMNS).reset_index(drop=True)


def patient_split(df, val_ratio=0.15, seed=42):
    # Group patients BEFORE stratifying: repeated studies/views never cross folds.
    patients = df.groupby("Subject_id", sort=False)[CLASS_NAMES].max()
    if len(patients) < 2:
        raise ValueError("至少需要两个患者才能划分独立验证集")
    tr, va = iterative_train_val(patients.to_numpy(np.float32), val_ratio, seed)
    return (df[df.Subject_id.isin(patients.index[tr])].reset_index(drop=True),
            df[df.Subject_id.isin(patients.index[va])].reset_index(drop=True))


def audit_splits(train, val, test=None, image_root=None):
    splits = {"train": train, "val": val}
    if test is not None:
        splits["test"] = test
    report = {"splits": {}, "patient_overlap": {}}
    store = ImageStore(image_root) if image_root is not None else None
    for name, df in splits.items():
        study = study_table(df, labeled=name != "test")
        item = {"images": len(df), "studies": len(study), "patients": df.Subject_id.nunique(),
                "max_views": int(df.groupby(ID_COLUMNS).size().max())}
        if name != "test":
            y = study[CLASS_NAMES].to_numpy(np.float32)
            item["positive_studies"] = dict(zip(CLASS_NAMES, y.sum(0).astype(int).tolist()))
            item["no_finding_cooccurs"] = int(((y[:, 9] > 0) & (y[:, :9].sum(1) > 0)).sum())
        report["splits"][name] = item
        if image_root is not None:
            missing = [p for p in df.image if not store.contains(p)]
            if missing:
                raise FileNotFoundError(f"{name}: 缺少 {len(missing)} 张图片，例: {missing[:3]}")
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = splits[a], splits[b]
            keys_x = set(map(tuple, x[ID_COLUMNS].to_numpy()))
            keys_y = set(map(tuple, y[ID_COLUMNS].to_numpy()))
            if keys_x & keys_y:
                raise ValueError(f"{a}/{b} 存在重复检查: {next(iter(keys_x & keys_y))}")
            def image_keys(frame):
                return {str((Path(image_root or ".") / p).resolve()).casefold() for p in frame.image}
            if image_keys(x) & image_keys(y):
                raise ValueError(f"{a}/{b} 存在相同图片路径，不能用于独立评估")
            report["patient_overlap"][f"{a}/{b}"] = len(set(x.Subject_id) & set(y.Subject_id))
    return report


class StudyDataset(Dataset):
    def __init__(self, df, image_root, transform, labeled=True, max_views=0):
        validate_manifest(df, labeled)
        self.root, self.transform = Path(image_root), transform
        self.store = ImageStore(image_root)
        self.labeled, self.max_views = labeled, int(max_views)
        # Materialize compact metadata once. Pandas indexing and conversions
        # should not be repeated for every study in every training epoch.
        self.groups = []
        for key, group in df.groupby(ID_COLUMNS, sort=False):
            target = (group.iloc[0][CLASS_NAMES].to_numpy(np.float32).copy()
                      if labeled else np.zeros(10, np.float32))
            self.groups.append((key, tuple(group.image.tolist()), target))

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        key, paths, target = self.groups[index]
        if self.max_views and len(paths) > self.max_views:
            paths = random.sample(paths, self.max_views)
        views = []
        for name in paths:
            with self.store.open(name) as source:
                views.append(self.transform(source.convert("RGB")))
        return torch.stack(views), torch.from_numpy(target.copy()), key


def collate_studies(batch):
    images, labels, keys = zip(*batch)
    # Pack actual views only; padded images must not affect BatchNorm or attention.
    groups = torch.repeat_interleave(torch.arange(len(batch)), torch.tensor([len(x) for x in images]))
    return torch.cat(images), groups, torch.stack(labels), list(keys)
