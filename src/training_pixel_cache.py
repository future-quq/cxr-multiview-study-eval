"""Lossless deterministic letterbox pixels; the original ZIP remains authoritative."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image
import torch

from .data import StudyDataset
from .image_store import ImageStore
from .io_utils import write_json
from .transforms import LetterBox, build_transforms


def source_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def build_cache(source, names, directory, size=320, workers=8):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'metadata.json').exists() or (directory / 'pixels.npy').exists():
        raise FileExistsError('Preserve existing pixel cache; use a new directory')
    names = list(names)
    if not names or len(set(names)) != len(names):
        raise ValueError('Cache image names must be nonempty and unique')
    identity = source_identity(source)
    began = time.perf_counter()
    pixels = np.lib.format.open_memmap(directory / 'pixels.npy', mode='w+', dtype=np.uint8,
                                    shape=(len(names), size, size, 3))
    local = threading.local()
    stores = []
    letterbox = LetterBox(size)
    transform = build_transforms(size, normalization='imagenet')
    def prepare(item):
        index, name = item
        if not hasattr(local, 'store'):
            local.store = ImageStore(source)
            stores.append(local.store)
        with local.store.open(name) as image:
            baseline = letterbox(image.convert('RGB'))
            # Reuse the already verified native-gray path, but verify every
            # original here as well before admitting it to the training cache.
            fast = letterbox(image if image.mode == 'L' else image.convert('RGB'))
            original = np.asarray(baseline)
            if not np.array_equal(original, np.asarray(fast)):
                raise ValueError(f'Native-gray pixel parity failed: {name}')
            pixels[index] = original
            restored = Image.fromarray(np.asarray(pixels[index]))
            if not torch.equal(transform(baseline), transform(restored)):
                raise ValueError(f'Normalized input parity failed: {name}')
            return image.mode
    modes = {}
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for count, mode in enumerate(pool.map(prepare, enumerate(names)), 1):
                modes[mode] = modes.get(mode, 0) + 1
                if count % 250 == 0 or count == len(names):
                    pixels.flush()
                    write_json(directory / 'progress.json', dict(status='building', images_done=count,
                               images_total=len(names), elapsed_seconds=time.perf_counter()-began,
                               workers=workers))
        pixels.flush()
    finally:
        for store in stores:
            store.close()
    if source_identity(source) != identity:
        raise ValueError('Original source changed while building the cache')
    report = dict(status='complete', format_version=1, size=size, names=names, source=identity,
                  shape=list(pixels.shape), dtype='uint8', modes=modes, parity_images=len(names),
                  normalized_input_parity='torch.equal for every image, ImageNet normalization',
                  pixels_sha256=file_digest(directory / 'pixels.npy'),
                  bytes=(directory / 'pixels.npy').stat().st_size,
                  seconds=time.perf_counter()-began, workers=workers)
    write_json(directory / 'metadata.json', report)
    write_json(directory / 'progress.json', {k: v for k, v in report.items() if k != 'names'})
    return report


class PixelCache:
    def __init__(self, directory, source, size):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / 'metadata.json').read_text(encoding='utf-8'))
        if self.metadata.get('status') != 'complete':
            raise ValueError('Pixel cache must be complete')
        if self.metadata.get('source') != source_identity(source):
            raise ValueError('Pixel cache source identity changed')
        if self.metadata.get('size') != size or self.metadata.get('parity_images') != len(self.metadata['names']):
            raise ValueError('Pixel cache size/parity mismatch')
        if (self.directory / 'pixels.npy').stat().st_size != self.metadata['bytes']:
            raise ValueError('Pixel cache byte length mismatch')
        self.index = {name: i for i, name in enumerate(self.metadata['names'])}
        self.pixels = None

    def image(self, name):
        if self.pixels is None:
            self.pixels = np.load(self.directory / 'pixels.npy', mmap_mode='r', allow_pickle=False)
            if list(self.pixels.shape) != self.metadata['shape'] or self.pixels.dtype != np.uint8:
                raise ValueError('Pixel cache shape/dtype mismatch')
        return Image.fromarray(np.asarray(self.pixels[self.index[name]]))

    def __getstate__(self):
        return {**self.__dict__, 'pixels': None}


class CachedStudyDataset(StudyDataset):
    def __init__(self, df, image_root, transform, labeled=True, max_views=0):
        operations = getattr(transform, 'transforms', [])
        if (len(operations) != 3 or not isinstance(operations[0], LetterBox)
                or type(operations[1]).__name__ != 'ToTensor'
                or type(operations[2]).__name__ != 'Normalize'):
            raise ValueError('Pixel cache requires deterministic letterbox preprocessing')
        if max_views:
            raise ValueError('Pixel cache training must retain all views')
        super().__init__(df, image_root, transform, labeled, max_views)
        self.cache = PixelCache(os.environ['CHEST_PIXEL_CACHE'], image_root, operations[0].size)
        if any(path not in self.cache.index for _, paths, _ in self.groups for path in paths):
            raise ValueError('Pixel cache is missing manifest images')

    def __getitem__(self, index):
        key, paths, target = self.groups[index]
        views = []
        for name in paths:
            with self.cache.image(name) as image:
                views.append(self.transform(image))
        return torch.stack(views), torch.from_numpy(target.copy()), key
