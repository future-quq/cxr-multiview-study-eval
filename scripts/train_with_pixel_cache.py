"""Run the unchanged trainer with audited deterministic pixels and CPU settings."""
import json
import os
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import train
from src.training_pixel_cache import CachedStudyDataset
from src.io_utils import write_json


def main(argv=None):
    args = train.parse_args(argv)
    if (not args.deterministic_training or args.img_size != 320
            or args.resize_mode != 'letterbox' or args.hflip):
        raise ValueError('Cached launcher only supports the audited deterministic 320px recipe')
    cache = Path(os.environ['CHEST_PIXEL_CACHE']).resolve()
    metadata = json.loads((cache / 'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('status') != 'complete':
        raise ValueError('Cache is not complete')
    threads = int(os.environ.get('CHEST_CPU_THREADS', '4'))
    original_runtime = train.configure_runtime
    def runtime():
        original_runtime()
        torch.set_num_threads(threads)
    train.configure_runtime = runtime
    train.StudyDataset = CachedStudyDataset
    write_json(Path(args.out) / 'pixel_cache_runtime.json', dict(
        cache=str(cache), pixels_sha256=metadata['pixels_sha256'], images=metadata['parity_images'],
        cpu_threads=threads, num_workers=args.num_workers,
        batch_size=args.batch_size, accum_steps=args.accum_steps,
        input_policy='unchanged; byte-identical deterministic letterbox pixels'))
    return train.main(argv)


if __name__ == '__main__':
    main()
