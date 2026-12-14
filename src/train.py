"""Study-level training with warmup, exact accumulation, EMA selection and resume."""
import argparse
import hashlib
import json
import math
import os
import ctypes
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import (load_manifest, resolve_image_root, StudyDataset, collate_studies,
                   audit_splits, study_table)
from .ema import ModelEMA
from .distillation import DistillationLoss, TeacherTargets, validate_distillation_options
from .engine import infer_models_loader
from .io_utils import (set_seed, get_device, configure_runtime, env_info, setup_logger, write_json,
                       checkpoint_payload, load_checkpoint, capture_rng, restore_rng)
from .labels import CLASS_NAMES
from .losses import build_loss, positive_weights
from .metrics import calculate_metrics
from .model import ARCHITECTURES, POOLING_MODES, SPATIAL_POOLING_MODES, build_model
from .transforms import build_transforms


def parse_args(argv=None):
    p = argparse.ArgumentParser("2026 胸片比赛：检查级多标签训练")
    p.add_argument("--config", default="", help="JSON 配方；命令行参数优先")
    p.add_argument("--train-csv", default="data/official/train.csv")
    p.add_argument("--val-csv", default="data/official/val.csv")
    p.add_argument("--img-root", default=None)
    p.add_argument("--arch", default="efficientnet_v2_s", choices=ARCHITECTURES)
    p.add_argument("--pooling", default="attention", choices=POOLING_MODES)
    p.add_argument("--spatial-pooling", default="avg", choices=SPATIAL_POOLING_MODES,
                   help="一张图内部的空间汇总，与检查内 --pooling 分开")
    p.add_argument("--lse-gamma", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--pretrained", action="store_true", help="仅在主办方确认后启用 ImageNet 权重")
    p.add_argument("--img-size", type=int, default=320)
    p.add_argument("--resize-mode", default="letterbox", choices=["letterbox", "stretch"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4, help="每个 micro-batch 的检查数")
    p.add_argument("--accum-steps", type=int, default=4, help="默认有效 batch=16 次检查")
    p.add_argument("--max-views", type=int, default=2, help="训练时最多抽取几张图；验证使用全部图片")
    p.add_argument("--num-workers", type=int, default=0, help="Windows 默认 0，Linux 可设 4")
    p.add_argument("--lr", type=float, default=None, help="未给出：从零 8e-4，预训练 8e-5")
    p.add_argument("--head-lr-mult", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float, default=3)
    p.add_argument("--min-lr-ratio", type=float, default=0.02)
    p.add_argument("--loss", choices=["bce", "asl"], default="bce")
    p.add_argument("--pos-weight", action="store_true", help="可选平方根类权重；不与 ASL 默认叠加")
    p.add_argument("--asl-gamma-neg", type=float, default=4)
    p.add_argument("--asl-gamma-pos", type=float, default=0)
    p.add_argument("--asl-clip", type=float, default=0.05)
    p.add_argument("--asl-detach-focal-weight", action="store_true",
                   help="ASL 聚焦权重不反向传播，便于对照官方 ASL 训练配方")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--amp-dtype",choices=['float16','bfloat16'],default='float16',
                   help="训练AMP类型；验证和部署保持FP16协议")
    p.add_argument("--strict-updates",action='store_true',help="非有限梯度或AMP跳步立即报错，保护等更新预算")
    p.add_argument('--expected-initial-state',default='',help='可选初始模型SHA256；不符时在训练前拒绝')
    p.add_argument('--stop-after-epoch',type=int,default=0,help='在指定绝对轮次存盘后结束本次进程，保留总训练预算')
    p.add_argument("--hflip", type=float, default=0.0, help="训练水平翻转概率，默认关闭")
    p.add_argument('--student-augmentation', choices=['none', 'mild'], default='none',
                   help='显式学生增强；mild保留全部视图，KD老师仍使用确定性原图缓存')
    p.add_argument("--distill-cache", default="", help="仅训练集的检查级教师原始 logits CSV，邻接同名 JSON")
    p.add_argument("--distill-alpha", type=float, default=0.0, help="教师损失权重 [0,1)，0 为原监督训练")
    p.add_argument("--distill-temperature", type=float, default=1.0)
    p.add_argument("--deterministic-training", action="store_true",
                   help="全部检查图片与 eval 预处理；KD 自动启用，alpha=0 对照可显式启用")
    p.add_argument("--early-stop", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--view-batch-size", type=int, default=16, help="验证编码器每次处理图片数")
    p.add_argument("--resume", default="", help="从同一配方的 last.pth 续训")
    p.add_argument("--out", default="outputs/efficientnet_v2_s")
    preliminary, _ = p.parse_known_args(argv)
    if preliminary.config:
        values = json.loads(Path(preliminary.config).read_text(encoding="utf-8"))
        known = {action.dest for action in p._actions} - {"help", "config"}
        unknown = set(values) - known
        if unknown:
            p.error(f"配置文件含未知参数: {sorted(unknown)}")
        p.set_defaults(**values)
    args = p.parse_args(argv)
    if args.amp_dtype not in ('float16','bfloat16'):
        p.error('Unknown amp_dtype in recipe')
    if not 0<=args.stop_after_epoch<=args.epochs:
        p.error('stop_after_epoch must be 0 or within the fixed epoch budget')
    if args.lr is None:
        args.lr = 8e-5 if args.pretrained else 8e-4
    if args.head_lr_mult is None:
        args.head_lr_mult = 5.0 if args.pretrained else 1.0
    if min(args.epochs, args.batch_size, args.accum_steps, args.max_views, args.view_batch_size) < 1:
        p.error("epochs/batch-size/accum-steps/max-views/view-batch-size 必须为正数")
    if not 0 <= args.hflip <= 1 or not 0 <= args.dropout < 1 or args.lr <= 0:
        p.error("hflip/dropout/lr 超出范围")
    if args.num_workers < 0 or args.warmup_epochs < 0 or not 0 < args.min_lr_ratio <= 1:
        p.error("num-workers/warmup-epochs/min-lr-ratio 超出范围")
    if args.asl_gamma_neg < 0 or args.asl_gamma_pos < 0 or not 0 <= args.asl_clip < 1:
        p.error("ASL gamma 必须非负，clip 必须位于 [0, 1)")
    if args.spatial_pooling not in SPATIAL_POOLING_MODES or not math.isfinite(args.lse_gamma) or args.lse_gamma <= 0:
        p.error("未知空间汇总方式，或 LSE gamma 不是有限正数")
    try:
        validate_distillation_options(args.distill_alpha, args.distill_temperature)
    except ValueError as error:
        p.error(str(error))
    if args.distill_alpha > 0:
        if not args.distill_cache:
            p.error("蒸馏需要 --distill-cache；启用后强制全部检查图片、确定性预处理")
        args.deterministic_training = True
    if args.deterministic_training and args.hflip != 0:
        p.error("确定性全视图训练必须 hflip=0")
    if args.student_augmentation not in ('none', 'mild'):
        p.error('Unknown student augmentation recipe')
    if args.student_augmentation == 'mild' and (not args.deterministic_training or args.hflip):
        p.error('Mild student augmentation requires all-view deterministic teacher policy and hflip=0')
    return args


def build_training_inputs(args, frame, root, preprocess, device):
    """Shared by actual training and the short capacity profiler."""
    teacher = (TeacherTargets.load(args.distill_cache, args.train_csv, frame, preprocess)
               if args.distill_alpha > 0 else None)
    student_augmentation = getattr(args, 'student_augmentation', 'none')
    dataset = StudyDataset(
        frame, root, build_transforms(**preprocess,
            train=student_augmentation == 'mild' or not args.deterministic_training, hflip=args.hflip),
        max_views=0 if args.deterministic_training else args.max_views)
    targets = torch.from_numpy(study_table(frame)[CLASS_NAMES].to_numpy(np.float32))
    weights = positive_weights(targets).to(device) if args.pos_weight else None
    criterion = build_loss(args.loss, weights, args.asl_gamma_neg, args.asl_clip,
                           gamma_pos=args.asl_gamma_pos,
                           detach_focal_weight=args.asl_detach_focal_weight).to(device)
    if teacher is not None:
        criterion = DistillationLoss(criterion, args.distill_alpha, args.distill_temperature).to(device)
    return dataset, criterion, teacher


def accumulation_weight(batch_index, batch_studies, total_studies, batch_size, accum_steps):
    first_sample = (batch_index // accum_steps) * accum_steps * batch_size
    window_size = min(batch_size * accum_steps, total_studies - first_sample)
    return batch_studies / window_size


def make_scheduler(optimizer, updates_per_epoch, args):
    total = max(1, updates_per_epoch * args.epochs)
    warmup = min(int(updates_per_epoch * args.warmup_epochs), total - 1)
    def factor(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup - 1)))
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_epoch(model, loader, criterion, optimizer, scaler, scheduler, ema, device, args, statistics=None,
                teacher_targets=None, progress_callback=None):
    if device.type == "cuda":
        torch.cuda.synchronize()
    began = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum, samples, updates, image_count = 0.0, 0, 0, 0
    amp = device.type == "cuda" and not args.no_amp
    amp_dtype=torch.bfloat16 if getattr(args,'amp_dtype','float16')=='bfloat16' else torch.float16
    for index, (images, groups, labels, keys) in enumerate(loader):
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        groups, labels = groups.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp,dtype=amp_dtype):
            logits = model(images, groups, len(keys))
            if teacher_targets is None:
                loss = criterion(logits, labels)
            else:
                loss = criterion(logits, labels, teacher_targets.batch(keys, device))
        if not torch.isfinite(loss):
            raise RuntimeError(f"训练损失非有限值: {loss.item()}")
        weight = accumulation_weight(index, len(keys), len(loader.dataset), args.batch_size, args.accum_steps)
        scaler.scale(loss * weight).backward()
        last = index + 1 == len(loader)
        if (index + 1) % args.accum_steps == 0 or last:
            scaler.unscale_(optimizer)
            grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if (getattr(args,'strict_updates',False) or (amp and amp_dtype==torch.bfloat16)) and not torch.isfinite(grad_norm):
                raise RuntimeError('Nonfinite gradient; stopping before optimizer update to preserve the fixed budget')
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # Overflow-skipped steps must not advance the scheduler/EMA.
            if scaler.get_scale() >= old_scale:
                scheduler.step()
                if ema is not None:
                    ema.update(model)
                updates += 1
            elif getattr(args,'strict_updates',False):
                raise RuntimeError('AMP skipped an optimizer update; strict update budget rejected the run')
            optimizer.zero_grad(set_to_none=True)
        loss_sum += loss.item() * len(keys)
        samples += len(keys)
        image_count += len(images)
        if progress_callback is not None and (index == 0 or (index + 1) % 25 == 0 or last):
            progress_callback(micro_batches_done=index + 1, micro_batches_total=len(loader),
                              studies_done=samples, studies_total=len(loader.dataset), images_done=image_count,
                              optimizer_updates=updates, mean_loss=loss_sum / samples,
                              elapsed_seconds=time.perf_counter() - began)
    if device.type == "cuda":
        torch.cuda.synchronize()
    if statistics is not None:
        elapsed = time.perf_counter() - began
        statistics.update(train_seconds=elapsed, train_studies=samples, train_images=image_count,
                          studies_per_second=samples / elapsed, images_per_second=image_count / elapsed)
    return loss_sum / samples, updates


def _atomic_save(value, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def state_fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(tensor.dtype).encode('ascii'))
        digest.update(str(tuple(tensor.shape)).encode('ascii'))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _save_validation(path, keys, probs):
    import pandas as pd
    data = {"Subject_id": [x[0] for x in keys], "Study_id": [x[1] for x in keys]}
    data.update({name: probs[:, i] for i, name in enumerate(CLASS_NAMES)})
    pd.DataFrame(data).to_csv(path, index=False, encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    configure_runtime()
    set_seed(args.seed)
    device = get_device(args.device)
    if device.type=='cuda' and not args.no_amp and args.amp_dtype=='bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Selected CUDA device does not support BF16')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "best.pth").exists() and not args.resume:
        raise FileExistsError(f"{out} 已有模型；换 --out 或使用 --resume，避免覆盖实验")
    log = setup_logger(out / "train_log.txt")
    log.info("环境: %s", env_info())
    train_df, val_df = load_manifest(args.train_csv), load_manifest(args.val_csv)
    args.img_root = resolve_image_root(args.train_csv, args.img_root)
    audit = audit_splits(train_df, val_df, image_root=args.img_root)
    write_json(out / "data_audit.json", audit)
    overlap = audit["patient_overlap"]["train/val"]
    if overlap:
        log.warning("官方 train/val 有 %d 个共同患者；保留官方划分，额外自建验证须按患者分组", overlap)
    normalization = "imagenet" if args.pretrained else "gray"
    preprocess = {"img_size": args.img_size, "resize_mode": args.resize_mode, "normalization": normalization}
    train_ds, criterion, teacher_targets = build_training_inputs(
        args, train_df, args.img_root, preprocess, device)
    if teacher_targets is not None:
        log.info("离线蒸馏启用：alpha=%.3f T=%.3f", args.distill_alpha, args.distill_temperature)
    if args.deterministic_training:
        log.warning("训练保留全部检查图片，忽略 max_views=%d；学生增强=%s，教师缓存保持确定性原图策略",
                    args.max_views, args.student_augmentation)
    val_ds = StudyDataset(val_df, args.img_root, build_transforms(**preprocess))
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                     pin_memory=device.type == "cuda", collate_fn=collate_studies)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    y_val = study_table(val_df)[CLASS_NAMES].to_numpy(np.float32)
    eligible = int((y_val.std(0) > 0).sum())
    if eligible == 0:
        raise ValueError("验证集没有任何同时含正负样本的类别，无法按 AUC 选模型")
    if eligible < 10:
        log.warning("仅 %d/10 个类别的验证 AUC 有定义；逐类指标会列出其余类别", eligible)
    config = vars(args).copy()
    config["dataset_fingerprints"] = {
        "train_manifest_sha256": hashlib.sha256(Path(args.train_csv).read_bytes()).hexdigest(),
        "val_manifest_sha256": hashlib.sha256(Path(args.val_csv).read_bytes()).hexdigest(),
    }
    config["normalization"] = normalization
    config["distillation_fingerprint"] = teacher_targets.fingerprint() if teacher_targets is not None else None
    config["environment"] = env_info()
    config['validation_amp_dtype']='float16' if device.type=='cuda' and not args.no_amp else 'float32'
    config['runtime_console_window'] = int(ctypes.windll.kernel32.GetConsoleWindow()) if os.name=='nt' else None
    model = build_model(args.arch, args.pooling, args.dropout, args.pretrained,
                        spatial_pooling=args.spatial_pooling, lse_gamma=args.lse_gamma).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    config['initial_state_sha256'] = state_fingerprint(model)
    if args.expected_initial_state and config['initial_state_sha256']!=args.expected_initial_state:
        raise ValueError('Initial model does not match the preregistered state fingerprint')
    size_mb = sum(x.numel() * x.element_size() for x in model.state_dict().values()) / 1e6
    log.info("%s / %s | %.1f MB | 训练 %d 次检查，验证 %d 次检查 | 有效 batch=%d",
             args.arch, args.pooling, size_mb, len(train_ds), len(val_ds), args.batch_size * args.accum_steps)
    if size_mb > 500:
        raise ValueError("模型权重超过 500MB")
    backbone = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in backbone}
    head = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr},
                                   {"params": head, "lr": args.lr * args.head_lr_mult}],
                                  weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, math.ceil(len(train_loader) / args.accum_steps), args)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.no_amp and args.amp_dtype=='float16')
    ema = None if args.no_ema else ModelEMA(model, args.ema_decay)
    start_epoch, best_score, best_f1, stale, history = 0, -1.0, -1.0, 0, []
    if args.resume:
        state = load_checkpoint(args.resume)
        if state.get("format_version") != 2 or "optimizer" not in state:
            raise ValueError("续训需要新版 last.pth")
        required = ["arch", "pooling", "dropout", "img_size", "resize_mode", "pretrained", "loss",
                    "lr", "head_lr_mult", "weight_decay", "batch_size", "accum_steps", "max_views",
                    "epochs", "warmup_epochs", "min_lr_ratio", "no_ema", "ema_decay", "seed",
                    "pos_weight", "asl_gamma_neg", "asl_gamma_pos", "asl_clip",
                    "asl_detach_focal_weight", "spatial_pooling", "lse_gamma", "hflip", "grad_clip",
                    "distill_alpha", "distill_temperature", "distillation_fingerprint", "deterministic_training",
                    "amp_dtype","strict_updates","no_amp","expected_initial_state","student_augmentation"]
        # v1.1 did not store the two new ASL options; those defaults reproduce it.
        legacy_defaults = {"asl_gamma_pos": 0, "asl_detach_focal_weight": False,
                           "spatial_pooling": "avg", "lse_gamma": 1.0,
                           "distill_alpha": 0.0, "distill_temperature": 1.0,
                           "distillation_fingerprint": None, "deterministic_training": False,
                           "amp_dtype":"float16","strict_updates":False,"no_amp":False,'expected_initial_state':'',
                           'student_augmentation':'none'}
        changed = [k for k in required
                   if state["training"].get(k, legacy_defaults.get(k)) != config[k]]
        if changed:
            raise ValueError(f"续训需保持原配方，变化字段: {changed}")
        recorded_data = state["training"].get("dataset_fingerprints")
        if recorded_data is not None and recorded_data != config["dataset_fingerprints"]:
            raise ValueError("续训的数据清单发生变化，请使用独立实验目录重新训练")
        if recorded_data is None:
            log.warning("旧权重未记录数据清单指纹，无法核对原训练/验证清单是否变化")
        if Path(state["training"]["out"]).resolve() != out.resolve() or not (out / "best.pth").is_file():
            raise ValueError("请在原 --out 目录续训，并保留 best.pth")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if ema is not None:
            ema.load_state_dict(state["ema_state"])
        start_epoch, best_score, stale = state["epoch"] + 1, state["best_score"], state["stale"]
        best_f1 = state["best_f1"]
        history = state["history"]
        restore_rng(state["rng"])
        config['initial_state_sha256'] = state['training'].get('initial_state_sha256')
        log.info("从 epoch %d 继续，历史最佳 Macro-AUC=%.5f", start_epoch + 1, best_score)
    # A rejected resume must not overwrite the original experiment recipe.
    write_json(out / "config.json", config)
    def progress(**values):
        record = dict(status='running', pid=os.getpid(), epoch=epoch + 1, epochs=args.epochs,
                      distill_alpha=args.distill_alpha, updated_local=time.strftime('%Y-%m-%d %H:%M:%S'), **values)
        temp = out / 'progress.pending.json'
        write_json(temp, record)
        temp.replace(out / 'progress.json')
    for epoch in range(start_epoch, args.stop_after_epoch or args.epochs):
        began = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        performance = {}
        progress(stage='training')
        train_loss, updates = train_epoch(model, train_loader, criterion, optimizer, scaler,
                                          scheduler, ema, device, args, performance, teacher_targets,
                                          lambda **values: progress(stage='training', **values))
        if args.strict_updates and updates!=math.ceil(len(train_loader)/args.accum_steps):
            raise RuntimeError('Completed epoch does not match the planned successful update budget')
        candidates = [("raw", model)] + ([("ema", ema.shadow)] if ema is not None else [])
        validation_began = time.perf_counter()
        progress(stage='validation')
        all_probs, targets, keys = infer_models_loader(
            [candidate for _, candidate in candidates], val_loader, device,
            not args.no_amp, args.view_batch_size)
        selected = None
        for (source, candidate), probs in zip(candidates, all_probs):
            metrics = calculate_metrics(targets, probs)
            score = metrics["mean_auc"]
            if selected is None or (score, metrics["macro_f1"]) > (selected[0], selected[3]["macro_f1"]):
                selected = (score, source, candidate, metrics, probs, keys)
        score, source, candidate, metrics, probs, keys = selected
        row = {"epoch": epoch + 1, "train_loss": train_loss, "mean_auc": score,
               "mean_ap": metrics["mean_ap"], "macro_f1": metrics["macro_f1"],
               "weight_source": source, "optimizer_updates": updates,
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - began,
               "validation_seconds": time.perf_counter() - validation_began, **performance}
        if device.type == "cuda":
            row.update(peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                       peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
        history.append(row)
        log.info("epoch %d/%d | loss %.4f | Macro-AUC %.5f | Macro-F1@0.5 %.4f | %s | %.1fs",
                 epoch + 1, args.epochs, train_loss, score, metrics["macro_f1"], source, row["seconds"])
        if (score, metrics["macro_f1"]) > (best_score, best_f1):
            best_score, best_f1, stale = score, metrics["macro_f1"], 0
            best = checkpoint_payload(candidate, preprocess, config, metrics, epoch, source)
            _atomic_save(best, out / "best.pth")
            write_json(out / "val_metrics.json", metrics)
            _save_validation(out / "val_probabilities.csv", keys, probs)
        else:
            stale += 1
        write_json(out / "history.json", history)
        state = checkpoint_payload(model, preprocess, config, metrics, epoch)
        state.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     scaler=scaler.state_dict(), ema_state=ema.state_dict() if ema else None,
                     best_score=best_score, best_f1=best_f1, stale=stale, history=history, rng=capture_rng())
        _atomic_save(state, out / "last.pth")
        progress(stage='epoch_saved', mean_auc=score, best_mean_auc=best_score)
        if args.early_stop > 0 and stale >= args.early_stop:
            log.info("连续 %d 轮检查级 Macro-AUC 未提升，停止训练", stale)
            break
    complete=len(history)>=args.epochs or (args.early_stop>0 and stale>=args.early_stop)
    log.info("本次进程结束，已保存 %d/%d 轮；最佳检查级 Macro-AUC=%.5f；推理使用 %s",len(history),args.epochs,best_score,out/'best.pth')
    # A completed no-op resume has no loop-local epoch; save its state directly.
    write_json(out / 'progress.json', dict(status='complete' if complete else 'epoch_boundary', pid=os.getpid(), epochs_completed=len(history),
               epochs=args.epochs, best_mean_auc=best_score, updated_local=time.strftime('%Y-%m-%d %H:%M:%S')))
    for handler in log.handlers[:]:
        handler.close()
        log.removeHandler(handler)


if __name__ == "__main__":
    main()
