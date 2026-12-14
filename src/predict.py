"""Official four-column CSV export with complete study probabilities retained."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import load_manifest, resolve_image_root, StudyDataset, collate_studies, study_table
from .engine import infer_loader
from .io_utils import get_device, configure_runtime, load_checkpoint, write_json
from .labels import CLASS_NAMES, CLASS_IDS, ID_COLUMNS, SUBMISSION_COLUMNS
from .model import build_model_from_ckpt
from .metrics import calculate_metrics
from .transforms import build_transforms


def combine_probabilities(predictions, weights=None):
    values = np.asarray(predictions, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] != 10:
        raise ValueError("集成概率需要形状 模型数×检查数×10")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("模型概率必须有限且位于 [0,1]")
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(values),) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("集成权重必须与模型数一致、有限、非负且总和大于 0")
    return np.average(values, axis=0, weights=weights)


def probabilities_frame(keys, probabilities):
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(keys), 10):
        raise ValueError("每次检查必须保留完整 10 类概率")
    data = {col: [k[i] for k in keys] for i, col in enumerate(ID_COLUMNS)}
    data.update({name: probabilities[:, i] for i, name in enumerate(CLASS_NAMES)})
    return pd.DataFrame(data)


def make_submission(keys, probabilities, mode="all", threshold=0.5):
    if mode not in ("positive", "all") or not 0 <= threshold <= 1:
        raise ValueError("提交模式/阈值无效")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(keys), 10) or not np.isfinite(probabilities).all():
        raise ValueError("提交概率必须是有限的 检查数×10 数组")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("提交概率超出 [0,1]")
    if len(set(keys)) != len(keys):
        raise ValueError("检查编号重复")
    subjects, studies = zip(*keys) if keys else ([], [])
    frame = pd.DataFrame({"Subject_id": np.repeat(subjects, 10),
                          "Study_id": np.repeat(studies, 10),
                          "Predict_class": np.tile(CLASS_IDS, len(keys)),
                          "Probability": probabilities.reshape(-1)})
    if mode == "positive":
        frame = frame[frame.Probability >= threshold]
    frame = frame.reset_index(drop=True)
    validate_submission(frame, keys, mode)
    return frame


def validate_submission(frame, expected_keys, mode="all"):
    if list(frame.columns) != SUBMISSION_COLUMNS:
        raise ValueError(f"提交必须严格包含四列 {SUBMISSION_COLUMNS}")
    if frame.duplicated([*ID_COLUMNS, "Predict_class"]).any():
        raise ValueError("相同检查/类别有重复行")
    ids = pd.to_numeric(frame.Predict_class, errors="raise")
    if not ids.isin(CLASS_IDS).all():
        raise ValueError("Predict_class 必须为 1..10 的整数")
    p = pd.to_numeric(frame.Probability, errors="raise").to_numpy()
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probability 必须为有限的 [0,1] 数值")
    got = set(map(tuple, frame[ID_COLUMNS].astype(str).to_numpy()))
    expected = set(expected_keys)
    if not got <= expected:
        raise ValueError("提交含不属于测试集的检查编号")
    if mode == "all" and (got != expected or len(frame) != len(expected) * 10):
        raise ValueError("全概率模式必须为每次测试检查输出全部 10 类")
    return {"studies": len(expected), "rows": len(frame), "studies_without_rows": len(expected - got)}


def parse_args(argv=None):
    p = argparse.ArgumentParser("2026 胸片比赛：检查级推理与提交")
    p.add_argument("--test-csv", default="data/official/test.csv")
    p.add_argument("--img-root", default=None)
    p.add_argument("--ckpt", nargs="+", required=True, help="只使用 best.pth；可以显式提供多个模型")
    p.add_argument("--weights", nargs="+", type=float, default=None, help="可选模型权重；默认等权")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--view-batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--tta", action="store_true", help="可选水平翻转，需重新验证延迟预算")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--submission-mode", choices=["positive", "all"], default="all",
                   help="all=官方要求的全部10类概率；positive仅作本地阈值诊断，不作为提交文件")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--evaluate", action="store_true", help="在有标注的验证集评估同一套集成/TTA参数")
    p.add_argument("--out", default="outputs/submission.csv")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configure_runtime()
    if min(args.batch_size, args.view_batch_size) < 1 or args.num_workers < 0:
        raise ValueError("batch 参数必须为正、num-workers 不能为负")
    device = get_device(args.device)
    manifest = load_manifest(args.test_csv, labeled=args.evaluate)
    root = resolve_image_root(args.test_csv, args.img_root)
    expected = list(map(tuple, study_table(manifest, labeled=False)[ID_COLUMNS].to_numpy()))
    all_probs, identities, specs = [], None, []
    for path in args.ckpt:
        ckpt = load_checkpoint(path)
        model = build_model_from_ckpt(ckpt).to(device).eval()
        if device.type == "cuda":
            model = model.to(memory_format=torch.channels_last)
        ds = StudyDataset(manifest, root, build_transforms(**ckpt["preprocess"]), labeled=args.evaluate)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda", collate_fn=collate_studies)
        probabilities, targets, keys = infer_loader(model, loader, device, not args.no_amp,
                                                     args.view_batch_size, args.tta)
        if keys != expected or (identities is not None and keys != identities):
            raise ValueError("检查顺序不一致，禁止直接融合概率")
        identities = keys
        all_probs.append(probabilities)
        specs.append({"checkpoint": str(path), "model": ckpt["model"], "preprocess": ckpt["preprocess"]})
        print(f"完成 {path}: {len(keys)} 次检查 / {len(manifest)} 张图片")
        del model
    probabilities = combine_probabilities(all_probs, args.weights)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    full_path = out.with_name(out.stem + "_probabilities.csv")
    probabilities_frame(identities, probabilities).to_csv(full_path, index=False, encoding="utf-8", float_format="%.9g")
    # Keep a ready-to-use four-column all-class variant as well as the wide
    # analysis table. Organizer clarification can then be applied without GPU.
    all_path = out.with_name(out.stem + "_all_classes.csv")
    make_submission(identities, probabilities, "all").to_csv(
        all_path, index=False, encoding="utf-8", float_format="%.9g")
    submission = make_submission(identities, probabilities, args.submission_mode, args.threshold)
    submission.to_csv(out, index=False, encoding="utf-8", float_format="%.9g")
    # Reopen the actual file, preserving identifiers, to validate the artifact.
    saved = pd.read_csv(out, dtype={col: str for col in ID_COLUMNS}, keep_default_na=False)
    report = validate_submission(saved, identities, args.submission_mode)
    report.update(mode=args.submission_mode, threshold=args.threshold, models=specs,
                  weights=args.weights, tta=args.tta, amp=device.type == "cuda" and not args.no_amp,
                  model_files_mb=sum(Path(p).stat().st_size for p in args.ckpt) / 1e6)
    report.update(all_classes_file=str(all_path),
                  exported_probability_fraction=len(submission) / (len(identities) * 10),
                  diagnostic_only=args.submission_mode != 'all',
                  submission_rule="2026-10-16 official page requires all 10 classes per study; omitted Gate defaults to 0.5")
    if args.evaluate:
        report["validation"] = calculate_metrics(targets, probabilities, args.threshold)
        print(f"验证 Macro-AUC={report['validation']['mean_auc']} | Macro-F1={report['validation']['macro_f1']:.5f}")
    write_json(out.with_suffix(".json"), report)
    print(f"提交: {out} | {report['rows']} 行 | 完整概率: {full_path}")
    if report["studies_without_rows"]:
        print(f"{report['studies_without_rows']} 次检查无类别达到阈值；完整概率已保存，未强制伪造阳性类别。")
    if report["model_files_mb"] > 500:
        raise ValueError("所选模型文件合计超过 500MB，请减少模型数")


if __name__ == "__main__":
    main()
