"""Measure decode-to-CSV latency using the exact study inference pipeline."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_manifest, resolve_image_root
from src.image_store import ImageStore
from src.engine import forward_studies
from src.io_utils import get_device, configure_runtime, env_info, load_checkpoint, write_json
from src.model import build_model_from_ckpt
from src.predict import combine_probabilities, make_submission
from src.transforms import build_transforms


def statistics(values):
    return {"mean_ms": float(np.mean(values)), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "max_ms": float(np.max(values))}


def main(argv=None):
    p = argparse.ArgumentParser("完整单图/多图检查推理延迟实测")
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--test-csv", default="data/official/test.csv")
    p.add_argument("--img-root", default=None)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--view-batch-size", type=int, default=16)
    p.add_argument("--weights", nargs="+", type=float, default=None)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--submission-mode", choices=["positive", "all"], default="positive")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--out", default="outputs/latency.json")
    args = p.parse_args(argv)
    configure_runtime()
    if args.n < 1 or args.warmup < 0 or args.view_batch_size < 1:
        raise ValueError("n/view-batch-size 必须为正，warmup 不能为负")
    device = get_device(args.device)
    manifest = load_manifest(args.test_csv, labeled=False)
    store = ImageStore(resolve_image_root(args.test_csv, args.img_root))
    groups = list(manifest.groupby(["Subject_id", "Study_id"], sort=False))
    specs = []
    for name in args.ckpt:
        checkpoint = load_checkpoint(name)
        model = build_model_from_ckpt(checkpoint).to(device).eval()
        if device.type == "cuda":
            model = model.to(memory_format=torch.channels_last)
        specs.append((model, build_transforms(**checkpoint["preprocess"])))
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize()
    @torch.inference_mode()
    def run(key, paths):
        probabilities = []
        for model, transform in specs:
            views = []
            for path in paths:
                with store.open(path) as source:
                    views.append(transform(source.convert("RGB")))
            images = torch.stack(views)
            indexes = torch.zeros(len(images), dtype=torch.long)
            with torch.autocast(device.type, enabled=device.type == "cuda" and not args.no_amp):
                logits = forward_studies(model, images, indexes, 1, args.view_batch_size, args.tta)
            probabilities.append(logits.float().sigmoid().cpu().numpy())
        probabilities = combine_probabilities(probabilities, args.weights)
        # Include result formatting/serialization, without reopening models each time.
        make_submission([key], probabilities, args.submission_mode, args.threshold).to_csv(index=False)
    for i in range(args.warmup):
        key, frame = groups[i % len(groups)]
        run(key, frame.image.tolist())
    single, studies, normalized = [], [], []
    for i in range(args.n):
        key, frame = groups[i % len(groups)]
        paths = frame.image.tolist()
        for subset, bucket in ((paths[:1], single), (paths, studies)):
            synchronize()
            start = time.perf_counter()
            run(key, subset)
            synchronize()
            bucket.append((time.perf_counter() - start) * 1000)
        normalized.append(studies[-1] / len(paths))
    total_mb = sum(Path(name).stat().st_size for name in args.ckpt) / 1e6
    result = {"environment": env_info(), "device": str(device), "n": args.n,
              "model_files_mb": total_mb, "tta": args.tta, "amp": device.type == "cuda" and not args.no_amp,
              "submission_mode": args.submission_mode, "threshold": args.threshold,
              "single_image": statistics(single), "whole_study": statistics(studies),
              "study_ms_per_image": statistics(normalized),
              "local_budget_pass": max(single) <= 100 and max(normalized) <= 100 and total_mb <= 500,
              "budget_check": "all measured single-image and whole-study per-image latencies <=100ms; total model files <=500MB",
              "scope": "decode + full-image resize/normalize + H2D + all models/TTA + study pooling + D2H + CSV serialization; excludes cold model loading",
              "official_device": "NVIDIA T4 16GB; rerun on this device for official verification"}
    result["local_budget_pass"] = bool(result["local_budget_pass"])
    write_json(args.out, result)
    print(f"设备: {device} | 模型合计 {total_mb:.1f} MB | 单图完整链路 P95 {result['single_image']['p95_ms']:.2f} ms")
    print(f"整次检查 P95 {result['whole_study']['p95_ms']:.2f} ms | 本机预算 {'通过' if result['local_budget_pass'] else '未通过'}")
    print(f"结果: {args.out}；官方限速需在 T4 上复测同一配置")
    return result


if __name__ == "__main__":
    main()
