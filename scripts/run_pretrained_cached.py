"""Use the original strict six-round supervisor with an audited faster data path."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.io_utils import write_json
from src.training_pixel_cache import file_digest
from scripts import run_pretrained_comparison


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', default='outputs/pretrained_kd_v1')
    parser.add_argument('--cache', required=True)
    parser.add_argument('--threads', type=int, required=True)
    parser.add_argument('--num-workers', type=int, default=0)
    args = parser.parse_args()
    cache = Path(args.cache).resolve()
    metadata = json.loads((cache / 'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('status') != 'complete' or file_digest(cache/'pixels.npy') != metadata['pixels_sha256']:
        raise ValueError('Pixel cache failed the completion/integrity gate')
    original_popen = subprocess.Popen
    def cached_popen(command, *positional, **kwargs):
        command = list(command)
        if '-m' in command and command[command.index('-m') + 1] == 'src.train':
            position = command.index('-m')
            command[position:position + 2] = [str(ROOT/'scripts/train_with_pixel_cache.py')]
            command += ['--num-workers', str(args.num_workers)]
            kwargs['env'] = {**kwargs.get('env', os.environ), 'CHEST_PIXEL_CACHE': str(cache),
                             'CHEST_CPU_THREADS': str(args.threads)}
        return original_popen(command, *positional, **kwargs)
    files = ['src/training_pixel_cache.py', 'scripts/train_with_pixel_cache.py',
             'scripts/run_pretrained_cached.py']
    write_json(Path(args.out)/'optimized_runtime.json', dict(
        activated_local=time.strftime('%Y-%m-%d %H:%M:%S'), cache=str(cache),
        cache_sha256=metadata['pixels_sha256'], cpu_threads=args.threads, num_workers=args.num_workers,
        runtime_source_sha256={name: file_digest(ROOT/name) for name in files},
        unchanged='model, microbatch4/accum4, initialization, sample manifests, targets, six-round budget',
        supervisor='original run_pretrained_comparison.py including source and update-budget guards'))
    subprocess.Popen = cached_popen
    try:
        run_pretrained_comparison.main(['--out', args.out])
    finally:
        subprocess.Popen = original_popen


if __name__ == '__main__':
    main()
