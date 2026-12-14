"""Reproducible CPU comparison; the reference is copied from the uploaded pipeline.

The embedded reference is only for timing, never used by training or submission.
"""
import argparse
import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import validate_manifest, ImageIndex, prepare_manifest, StudyDataset as UpdatedDataset, collate_studies
from src.labels import ID_COLUMNS, CLASS_NAMES
from src.engine import infer_models_loader
from src.model import build_model, ARCHITECTURES
from src.transforms import build_transforms
from src.io_utils import write_json, env_info
from scripts.make_synthetic import make_dataset

# Exact reference dataset and inference implementation from the original ZIP.
class StudyDataset(Dataset):
    def __init__(self, df, image_root, transform, labeled=True, max_views=0):
        validate_manifest(df, labeled)
        self.root, self.transform = Path(image_root), transform
        self.labeled, self.max_views = labeled, int(max_views)
        self.groups = [(key, group.reset_index(drop=True))
                       for key, group in df.groupby(ID_COLUMNS, sort=False)]

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        key, group = self.groups[index]
        paths = group.image.tolist()
        if self.max_views and len(paths) > self.max_views:
            paths = random.sample(paths, self.max_views)
        views = []
        for name in paths:
            path = self.root / name
            with Image.open(path) as source:
                views.append(self.transform(source.convert("RGB")))
        target = (torch.tensor(group.loc[0, CLASS_NAMES].to_numpy(np.float32).copy())
                  if self.labeled else torch.zeros(10))
        return torch.stack(views), target, key


def forward_studies(model, images, study_index, num_studies, view_batch_size=16, tta=False):
    def one_pass(x):
        features = torch.cat([model.encode_images(part) for part in x.split(view_batch_size)])
        return model.pool_features(features, study_index, num_studies)
    logits = one_pass(images)
    if tta:
        logits = (logits + one_pass(images.flip(-1))) * 0.5
    return logits


@torch.inference_mode()
def infer_loader(model, loader, device, amp=True, view_batch_size=16, tta=False):
    model.eval()
    predictions, targets, identities = [], [], []
    for images, groups, y, keys in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        groups = groups.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = forward_studies(model, images, groups, len(keys), view_batch_size, tta)
        predictions.append(logits.float().sigmoid().cpu().numpy())
        targets.append(y.numpy())
        identities.extend(keys)
    return np.concatenate(predictions), np.concatenate(targets), identities


def main():
    p = argparse.ArgumentParser("CPU 模拟数据固定权重对照；不评估医学效果")
    p.add_argument("--arch", choices=ARCHITECTURES, default="resnet18")
    p.add_argument("--studies", type=int, default=40)
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--source-size", type=int, default=192)
    p.add_argument("--repetitions", type=int, default=7)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="outputs/comparison_cpu.json")
    args = p.parse_args()
    if min(args.studies, args.img_size, args.source_size, args.repetitions, args.threads) < 1:
        p.error("所有数值参数必须为正")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    models = [build_model(args.arch, dropout=0).eval() for _ in range(2)]
    with tempfile.TemporaryDirectory(prefix="chest-compare-") as temporary:
        root = Path(temporary)
        images = make_dataset(root, size=args.source_size, n_train=40, n_val=args.studies, n_test=2)
        frame = prepare_manifest(root / "val.csv", ImageIndex(images))
        before = StudyDataset(frame, images, build_transforms(args.img_size))
        after = UpdatedDataset(frame, images, build_transforms(args.img_size))
        a = DataLoader(before, batch_size=4, collate_fn=collate_studies)
        b = DataLoader(after, batch_size=4, collate_fn=collate_studies)
        def baseline():
            return [infer_loader(m, a, torch.device("cpu"), view_batch_size=4)[0] for m in models]
        def optimized():
            return infer_models_loader(models, b, torch.device("cpu"), view_batch_size=4)[0]
        x, y = baseline(), optimized()
        error = max(float(np.max(np.abs(i - j))) for i, j in zip(x, y))
        if error > 1e-6:
            raise RuntimeError(f"固定权重预测差异超过容差: {error}")
        durations = {"baseline": [], "optimized": []}
        for rep in range(args.repetitions):
            functions = [("baseline", baseline), ("optimized", optimized)]
            for label, fn in (functions if rep % 2 == 0 else functions[::-1]):
                began = time.perf_counter()
                fn()
                durations[label].append(time.perf_counter() - began)
        medians = {key: statistics.median(value) for key, value in durations.items()}
        result = {"environment": {**env_info(), "device": "cpu", "threads": args.threads},
                  "arch": args.arch, "img_size": args.img_size, "source_image_size": args.source_size,
                  "studies": len(after), "images": len(frame), "models": 2,
                  "repetitions": args.repetitions, "max_probability_difference": error,
                  "seconds": durations, "median_seconds": medians,
                  "validation_speedup": medians["baseline"] / medians["optimized"],
                  "image_decodes_per_validation": {"baseline": 2 * len(frame), "optimized": len(frame)},
                  "scope": "synthetic CPU raw+EMA validation; not a GPU training benchmark or clinical result"}
        write_json(args.out, result)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
