"""Export raw study logits from a local format-2 teacher, training manifest only.

This adapter does not download or implement MedSigLIP. Use a separately evaluated
teacher trained on the same declared training manifest. No validation/test cache
is accepted by the student training pipeline.
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import load_manifest, resolve_image_root, StudyDataset, collate_studies, study_table
from src.distillation import sha256_file
from src.engine import forward_studies
from src.io_utils import configure_runtime, get_device, load_checkpoint, write_json, env_info
from src.labels import CLASS_NAMES, CLASS_IDS, ID_COLUMNS
from src.model import build_model_from_ckpt
from src.transforms import build_transforms


def parse_args(argv=None):
    parser = argparse.ArgumentParser("离线教师检查级 logits 导出；只处理训练集")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--img-root", default=None)
    parser.add_argument("--ckpt", required=True, help="本项目 format-2 教师 best.pth")
    parser.add_argument("--teacher-source", default="local_format2_checkpoint")
    parser.add_argument("--out", required=True, help="输出 CSV；metadata 保存为同名 .json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--view-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.view_batch_size) < 1 or args.num_workers < 0:
        parser.error("batch/view-batch-size 必须为正数，num-workers 必须非负")
    if not args.teacher_source.strip() or Path(args.out).suffix.lower() != ".csv":
        parser.error("teacher-source 不可为空，out 必须是 .csv")
    return args


@torch.inference_mode()
def main(argv=None):
    args = parse_args(argv)
    configure_runtime()
    device = get_device(args.device)
    output = Path(args.out)
    metadata_path = output.with_suffix(".json")
    if output.exists() or metadata_path.exists():
        raise FileExistsError("教师缓存已存在；换 --out 以保留可审计实验")
    frame = load_manifest(args.train_csv)
    checkpoint = load_checkpoint(args.ckpt)
    train_hash = sha256_file(args.train_csv)
    recorded_hash = checkpoint.get("training", {}).get("dataset_fingerprints", {}).get("train_manifest_sha256")
    if recorded_hash != train_hash:
        raise ValueError("教师 checkpoint 未记录相同训练清单 SHA256；不能证明该缓存仅针对其训练集")
    model = build_model_from_ckpt(checkpoint).to(device).eval()
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    preprocess = checkpoint["preprocess"]
    dataset = StudyDataset(frame, resolve_image_root(args.train_csv, args.img_root),
                           build_transforms(**preprocess), max_views=0)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        collate_fn=collate_studies)
    values, identities = [], []
    for images, groups, labels, keys in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda" and not args.no_amp):
            logits = forward_studies(model, images, groups, len(keys), args.view_batch_size)
        values.append(logits.float().cpu().numpy())
        identities.extend(keys)
    logits = np.concatenate(values)
    expected_keys = set(map(tuple, study_table(frame)[ID_COLUMNS].to_numpy()))
    if (logits.shape != (len(identities), len(CLASS_NAMES)) or not np.isfinite(logits).all()
            or len(set(identities)) != len(identities) or set(identities) != expected_keys):
        raise ValueError("教师输出非有限，或没有准确覆盖训练检查")
    table = pd.DataFrame({col: [key[i] for key in identities] for i, col in enumerate(ID_COLUMNS)})
    for i, name in enumerate(CLASS_NAMES):
        table[name] = logits[:, i]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".csv.tmp")
    table.to_csv(temporary, index=False, encoding="utf-8")
    os.replace(temporary, output)
    metadata = {
        "format_version": 1, "scope": "train_only", "target_type": "logits",
        "classes": CLASS_NAMES, "class_ids": CLASS_IDS, "train_manifest_sha256": train_hash,
        "targets_sha256": sha256_file(output), "studies": len(identities),
        "teacher": {"source": args.teacher_source, "weights_sha256": sha256_file(args.ckpt),
                    "adapter": "local_format2_checkpoint", "model": checkpoint["model"],
                    "weight_source": checkpoint.get("weight_source", "unknown")},
        "preprocess": preprocess, "view_policy": "all_manifest_images",
        "augmentation": "deterministic_eval", "environment": env_info(),
        "amp": device.type == "cuda" and not args.no_amp,
        "score_semantics": "Raw independent-label classifier logits; not calibrated probabilities and not text-generated confidence.",
        "provenance_limit": "Manifest/checkpoint hashes are checked; image bytes and truth of declared provenance are not audited.",
    }
    temporary_metadata = metadata_path.with_suffix(".json.tmp")
    write_json(temporary_metadata, metadata)
    os.replace(temporary_metadata, metadata_path)
    print(f"导出 {len(identities)} 次训练检查的 10 类 raw logits: {output}")
    print(f"教师来源与缓存指纹: {metadata_path}")
    return metadata


if __name__ == "__main__":
    main()
