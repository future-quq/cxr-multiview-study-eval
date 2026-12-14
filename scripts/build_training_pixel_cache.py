"""Build and audit deterministic train/validation inputs without changing training."""
import argparse
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_manifest, resolve_image_root
from src.training_pixel_cache import build_cache


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train = ROOT / 'data/official_zip/train.csv'
    val = ROOT / 'data/official_zip/val.csv'
    names = load_manifest(train).image.tolist() + load_manifest(val).image.tolist()
    if args.limit:
        import numpy as np
        names = [names[i] for i in np.random.default_rng(42).permutation(len(names))[:args.limit]]
    report = build_cache(resolve_image_root(train), names, args.out, workers=args.workers)
    print({k: v for k, v in report.items() if k != 'names'}, flush=True)


if __name__ == '__main__':
    main()
