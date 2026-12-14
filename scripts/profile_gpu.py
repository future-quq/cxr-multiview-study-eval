"""Profile production-size training memory and full inference without official data."""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ema import ModelEMA
from src.io_utils import configure_runtime, checkpoint_payload, env_info, write_json
from src.model import ARCHITECTURES, POOLING_MODES, SPATIAL_POOLING_MODES, build_model
from scripts.benchmark_latency import main as benchmark


def main():
    p = argparse.ArgumentParser("主配方 GPU 显存与完整推理测试（随机权重/模拟图）")
    p.add_argument("--arch", choices=ARCHITECTURES, default="efficientnet_v2_s")
    p.add_argument("--pooling", choices=POOLING_MODES, default="attention")
    p.add_argument("--spatial-pooling", choices=SPATIAL_POOLING_MODES, default="avg")
    p.add_argument("--lse-gamma", type=float, default=1.0)
    p.add_argument("--img-size", type=int, default=320)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--steps", type=int, default=20, help="计时训练步数")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out", default="outputs/gpu_profile")
    args = p.parse_args()
    if min(args.img_size, args.batch_size, args.views, args.steps) < 1 or args.warmup < 0:
        p.error("size/batch/views/steps 必须为正，warmup 不能为负")
    if not torch.cuda.is_available():
        raise RuntimeError("此测试需要 CUDA，CPU 可用 scripts/selftest.py")
    configure_runtime()
    device = torch.device("cuda")
    model = build_model(args.arch, args.pooling, spatial_pooling=args.spatial_pooling,
                        lse_gamma=args.lse_gamma).to(device, memory_format=torch.channels_last)
    ema = ModelEMA(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    images = torch.randn(args.batch_size * args.views, 3, args.img_size, args.img_size,
                         device=device).to(memory_format=torch.channels_last)
    groups = torch.repeat_interleave(torch.arange(args.batch_size, device=device), args.views)
    labels = torch.randint(0, 2, (args.batch_size, 10), device=device).float()
    print(f"训练容量测试: {args.arch}@{args.img_size}, {args.batch_size} 次检查 × {args.views} 张图", flush=True)
    durations = []
    for step in range(args.warmup + args.steps):
        if step == args.warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        began = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(images, groups, args.batch_size), labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)
        torch.cuda.synchronize()
        if step >= args.warmup:
            durations.append(time.perf_counter() - began)
    torch.cuda.synchronize()
    allocated = torch.cuda.max_memory_allocated() / 2**20
    reserved = torch.cuda.max_memory_reserved() / 2**20
    preprocess = {"img_size": args.img_size, "resize_mode": "letterbox", "normalization": "gray"}
    payload = checkpoint_payload(model, preprocess, {"profile_only": True})
    del optimizer, ema, images, groups, labels, loss, model
    torch.cuda.empty_cache()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chest-gpu-profile-") as temporary:
        root = Path(temporary)
        torch.save(payload, root / "profile.pth")
        del payload
        rows = []
        rng = np.random.default_rng(10)
        for study in range(3):
            for view in range(study + 1):
                path = root / f"study_{study}_view_{view}.jpg"
                noise = rng.integers(0, 256, (1200, 1024), np.uint8)
                Image.fromarray(noise).save(path, quality=90)
                rows.append({"image": path.name, "Subject_id": f"{study:05d}", "Study_id": f"{study:07d}"})
        pd.DataFrame(rows).to_csv(root / "test.csv", index=False)
        latency = benchmark(["--ckpt", str(root / "profile.pth"), "--test-csv", str(root / "test.csv"),
                             "--img-root", str(root), "--n", "12", "--warmup", "6", "--device", "cuda",
                             "--out", str(out / "latency.json")])
    result = {"environment": env_info(), "arch": args.arch, "img_size": args.img_size,
              "pooling": args.pooling, "spatial_pooling": args.spatial_pooling, "lse_gamma": args.lse_gamma,
              "batch_studies": args.batch_size, "views_per_study": args.views,
              "peak_allocated_mb": allocated, "peak_reserved_mb": reserved,
              "training_steps_passed": args.warmup + args.steps, "measured_steps": args.steps,
              "mean_training_step_ms": float(np.mean(durations) * 1000),
              "training_studies_per_second": args.batch_size / float(np.mean(durations)),
              "training_scope": "preloaded random tensor, backward, AdamW, EMA; excludes data loading and accumulation",
              "latency": latency,
              "data": "random weights and synthetic 1024x1200 JPGs; capacity/latency only"}
    write_json(out / "summary.json", result)
    print(f"训练通过 | 峰值已分配 {allocated:.0f} MiB / 已保留 {reserved:.0f} MiB | {out}")


if __name__ == "__main__":
    main()
