"""Train mild augmented students with clean teacher targets and unchanged validation."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from src import train
from src.augmented_pixel_cache import cached_dataset, augmentation_policy
from src.io_utils import write_json


def main(argv=None):
    args = train.parse_args(argv)
    if (args.student_augmentation != 'mild' or not args.deterministic_training
            or args.img_size != 320 or args.resize_mode != 'letterbox' or args.hflip):
        raise ValueError('Augmented cached entry requires registered mild/all-view/320px recipe')
    threads = int(os.environ.get('CHEST_CPU_THREADS', '4'))
    cache = Path(os.environ['CHEST_PIXEL_CACHE']).resolve()
    metadata = json.loads((cache/'metadata.json').read_text(encoding='utf-8'))
    runtime = train.configure_runtime
    dataset = train.StudyDataset
    def configure():
        runtime()
        torch.set_num_threads(threads)
    train.configure_runtime, train.StudyDataset = configure, cached_dataset
    try:
        write_json(Path(args.out)/'augmentation_runtime.json', dict(
            policy=augmentation_policy(), cache=str(cache), pixels_sha256=metadata['pixels_sha256'],
            cpu_threads=threads, num_workers=args.num_workers,
            batch_size=args.batch_size, accum_steps=args.accum_steps))
        return train.main(argv)
    finally:
        train.configure_runtime, train.StudyDataset = runtime, dataset


if __name__ == '__main__':
    main()
