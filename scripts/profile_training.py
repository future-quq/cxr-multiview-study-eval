"""Measure the actual data/augmentation/training pipeline before a long run."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_manifest, resolve_image_root, collate_studies
from src.ema import ModelEMA
from src.io_utils import configure_runtime, set_seed, get_device, env_info, write_json
from src.model import build_model
from src.train import parse_args, train_epoch, build_training_inputs,state_fingerprint


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="真实数据短训练计时；其余参数沿用 src.train，例如 --config / --num-workers / --device")
    parser.add_argument("--steps", type=int, default=20, help="计时的 micro-batch 数，不是优化器更新次数")
    parser.add_argument("--warmup-batches", type=int, default=2)
    parser.add_argument("--report", default="outputs/training_profile.json")
    parser.add_argument("--largest-studies", action="store_true",
                        help="按视图数从多到少短测容量；其吞吐不能外推整轮")
    profile, remaining = parser.parse_known_args(argv)
    if profile.steps < 1 or profile.warmup_batches < 0:
        parser.error("steps 必须为正，warmup-batches 不能为负")
    args = parse_args(remaining)
    configure_runtime()
    set_seed(args.seed)
    device = get_device(args.device)
    df = load_manifest(args.train_csv)
    root = resolve_image_root(args.train_csv, args.img_root)
    preprocess = {"img_size": args.img_size, "resize_mode": args.resize_mode,
                  "normalization": "imagenet" if args.pretrained else "gray"}
    if args.resume:
        parser.error("profiler does not restore checkpoints; omit --resume")
    dataset, criterion, teacher_targets = build_training_inputs(args, df, root, preprocess, device)
    model = build_model(args.arch, args.pooling, args.dropout, args.pretrained,
                        spatial_pooling=args.spatial_pooling, lse_gamma=args.lse_gamma).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    initial=state_fingerprint(model)
    if args.expected_initial_state and initial!=args.expected_initial_state:
        raise ValueError('Profile initial state does not match the registered training initialization')
    encoder = list(model.encoder.parameters())
    identities = {id(p) for p in encoder}
    head = [p for p in model.parameters() if id(p) not in identities]
    optimizer = torch.optim.AdamW(
        [{"params": encoder, "lr": args.lr}, {"params": head, "lr": args.lr * args.head_lr_mult}],
        weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.no_amp and args.amp_dtype=='float16')
    ema = None if args.no_ema else ModelEMA(model, args.ema_decay)
    ordering = (sorted(range(len(dataset)), key=lambda i: len(dataset.groups[i][1]), reverse=True)
                if profile.largest_studies else np.random.default_rng(args.seed).permutation(len(dataset)).tolist())

    def loader(batches):
        count = min(len(dataset), batches * args.batch_size)
        subset = Subset(dataset, ordering[:count])
        return DataLoader(subset, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=device.type == "cuda",
                          collate_fn=collate_studies)

    if profile.warmup_batches:
        train_epoch(model, loader(profile.warmup_batches), criterion, optimizer,
                    scaler, scheduler, ema, device, args, teacher_targets=teacher_targets)
    warmup_peak = torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    measured = loader(profile.steps)
    statistics = {}
    loss, updates = train_epoch(model, measured, criterion, optimizer,
                                scaler, scheduler, ema, device, args, statistics, teacher_targets)
    estimated = None if profile.largest_studies else len(dataset) / statistics["studies_per_second"]
    result = {"environment": env_info(), "device": str(device), "arch": args.arch,
              "pooling": args.pooling, "spatial_pooling": args.spatial_pooling, "lse_gamma": args.lse_gamma,
              "img_size": args.img_size, "batch_studies": args.batch_size,
              "accum_steps": args.accum_steps, "num_workers": args.num_workers,
              "max_training_views": dataset.max_views, "train_csv": str(args.train_csv),
              "deterministic_training": args.deterministic_training,
              "student_augmentation": getattr(args, 'student_augmentation', 'none'),
              "distill_alpha": args.distill_alpha, "distill_temperature": args.distill_temperature,
              "distillation_fingerprint": teacher_targets.fingerprint() if teacher_targets is not None else None,
              "sample_order": "largest_views_first" if profile.largest_studies else "seeded_random",
              "amp": device.type == "cuda" and not args.no_amp,
              "amp_dtype":args.amp_dtype,"strict_updates":args.strict_updates,
              "initial_state_sha256":initial,
              "warmup_peak_cuda_allocated_mib": warmup_peak,
              "dataset_studies": len(dataset), "measured_micro_batches": len(measured),
              "measured_optimizer_updates": updates, "warmup_batches_requested": profile.warmup_batches,
              "loss": loss, **statistics,
              "estimated_train_only_epoch_seconds": estimated,
              "estimated_train_only_run_hours": estimated * args.epochs / 3600 if estimated is not None else None,
              "scope": "image decode + augmentation + transfer + forward/backward + AdamW + optional EMA; excludes validation/checkpoints",
              "estimate_note": "短样本外推，不含验证/存盘，不代表实际完整训练耗时或医学分类效果"}
    if device.type == "cuda":
        result.update(peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                      gpu_total_mib=torch.cuda.get_device_properties(device).total_memory / 2**20)
    write_json(profile.report, result)
    print(f"{statistics['train_studies']} 次检查 / {statistics['train_images']} 张图，"
          f"{statistics['train_seconds']:.2f}s，{statistics['studies_per_second']:.2f} 次检查/s")
    if estimated is not None:
        print(f"估算单轮纯训练 {estimated / 60:.1f} min；不含验证、存盘，短测量不能保证整轮耗时。")
    print(f"结果: {profile.report}；本次不保存模型，也不会覆盖正式训练输出。")
    return result


if __name__ == "__main__":
    main()
