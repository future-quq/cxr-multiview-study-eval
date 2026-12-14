"""Paired full-pipeline measurements while temporarily pausing the active trainer."""
import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from src.data import load_manifest, resolve_image_root, collate_studies
from src.ema import ModelEMA
from src.io_utils import configure_runtime, set_seed, write_json
from src.model import build_model
from src import train
from src.training_pixel_cache import CachedStudyDataset, file_digest


def control_process(pid, suspend):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x0800, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        function = getattr(ctypes.WinDLL('ntdll'), 'NtSuspendProcess' if suspend else 'NtResumeProcess')
        function.argtypes = [ctypes.c_void_p]
        if function(handle) != 0:
            raise RuntimeError(f'Process control failed for {pid}')
    finally:
        kernel.CloseHandle(handle)


def run_case(arguments, cached, threads, workers, steps):
    configure_runtime()
    torch.set_num_threads(threads)
    set_seed(arguments.seed)
    device = torch.device('cuda')
    frame = load_manifest(arguments.train_csv)
    preprocess = dict(img_size=320, resize_mode='letterbox', normalization='imagenet')
    original_dataset = train.StudyDataset
    try:
        if cached:
            train.StudyDataset = CachedStudyDataset
        dataset, criterion, teacher = train.build_training_inputs(
            arguments, frame, resolve_image_root(arguments.train_csv), preprocess, device)
    finally:
        train.StudyDataset = original_dataset
    ordering = np.random.default_rng(42).permutation(len(dataset)).tolist()
    model = build_model(arguments.arch, arguments.pooling, arguments.dropout, True,
                        spatial_pooling=arguments.spatial_pooling, lse_gamma=arguments.lse_gamma).to(device)
    model = model.to(memory_format=torch.channels_last)
    initial = train.state_fingerprint(model)
    if initial != arguments.expected_initial_state:
        raise ValueError('Benchmark initialization differs from the registered experiment')
    encoder = list(model.encoder.parameters())
    ids = {id(p) for p in encoder}
    optimizer = torch.optim.AdamW([
        {'params': encoder, 'lr': arguments.lr},
        {'params': [p for p in model.parameters() if id(p) not in ids],
         'lr': arguments.lr * arguments.head_lr_mult}], weight_decay=arguments.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    ema = ModelEMA(model, arguments.ema_decay)
    def loader(count):
        return DataLoader(Subset(dataset, ordering[:count * 4]), batch_size=4, shuffle=False,
                          num_workers=workers, pin_memory=True, collate_fn=collate_studies)
    train.train_epoch(model, loader(4), criterion, optimizer, scaler, scheduler, ema,
                      device, arguments, teacher_targets=teacher)
    torch.cuda.reset_peak_memory_stats()
    statistics = {}
    events = []
    _, updates = train.train_epoch(model, loader(steps), criterion, optimizer, scaler, scheduler,
                                  ema, device, arguments, statistics, teacher,
                                  progress_callback=lambda **values: events.append(values))
    if updates != (steps + 3) // 4:
        raise ValueError('Short-test optimizer budget mismatch')
    result = dict(cached=cached, cpu_threads=threads, num_workers=workers, **statistics,
                  optimizer_updates=updates, initial_state_sha256=initial,
                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  estimated_training_epoch_minutes=len(dataset)/statistics['studies_per_second']/60)
    first, last = events[0], events[-1]
    result['steady_studies_per_second'] = ((last['studies_done'] - first['studies_done']) /
        (last['elapsed_seconds'] - first['elapsed_seconds']))
    result['estimated_steady_epoch_minutes'] = len(dataset)/result['steady_studies_per_second']/60
    del model, optimizer, ema, dataset, criterion, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--suspend-pid', type=int, required=True)
    parser.add_argument('--steps', type=int, default=64)
    args = parser.parse_args()
    out = Path(args.out)
    os.environ['CHEST_PIXEL_CACHE'] = str(Path(args.cache).resolve())
    os.environ['TORCH_HOME'] = str(ROOT / 'outputs/pretrained_kd_v1/pretrained_sources')
    metadata = json.loads((Path(args.cache) / 'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('status') != 'complete' or file_digest(Path(args.cache) / 'pixels.npy') != metadata['pixels_sha256']:
        raise ValueError('Cache completion/integrity verification failed')
    arguments = train.parse_args(['--config', str(ROOT/'outputs/pretrained_kd_v1/kd_recipe.json')])
    checkpoints = [ROOT/'outputs/pretrained_kd_v1'/arm/name
                   for arm in ('control', 'kd') for name in ('best.pth', 'last.pth')]
    checkpoint_hashes = {str(path): file_digest(path) for path in checkpoints}
    runs = []
    suspended = False
    try:
        control_process(args.suspend_pid, True)
        suspended = True
        write_json(out, dict(status='running', paused_pid=args.suspend_pid, runs=runs))
        for cached, threads, workers in [(False,4,0), (True,4,0), (True,1,0), (True,2,0),
                                        (True,4,2), (True,4,4), (False,4,0)]:
            print(f'Benchmark cached={cached} threads={threads} workers={workers}', flush=True)
            row = run_case(arguments, cached, threads, workers, args.steps)
            runs.append(row)
            print(json.dumps(row), flush=True)
            write_json(out, dict(status='running', paused_pid=args.suspend_pid, runs=runs))
    finally:
        if suspended:
            control_process(args.suspend_pid, False)
        unchanged = all(file_digest(path) == checkpoint_hashes[str(path)] for path in checkpoints)
        write_json(out, dict(status='complete' if len(runs)==7 else 'incomplete',
                            resumed_pid=args.suspend_pid, runs=runs,
                            official_checkpoint_hashes_unchanged=unchanged,
                            scope='paired 256-study pipeline short tests; no official weights saved'))


if __name__ == '__main__':
    main()
