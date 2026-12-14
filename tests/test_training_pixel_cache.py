import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data import StudyDataset
from src.labels import CLASS_NAMES
from src.transforms import build_transforms


def images(tmp_path):
    import io
    archive = tmp_path / 'images.zip'
    names = ['one.jpg', 'two.png', 'three.png']
    rng = np.random.default_rng(17)
    with zipfile.ZipFile(archive, 'w') as store:
        for index, name in enumerate(names):
            array = rng.integers(0, 256, (37 + index, 53, *(() if index == 0 else (3,))), dtype=np.uint8)
            image = Image.fromarray(array)
            data = io.BytesIO()
            image.save(data, format='JPEG' if index == 0 else 'PNG')
            store.writestr(name, data.getvalue())
    frame = pd.DataFrame([dict(image=name, Subject_id=str(i // 2), Study_id=str(i // 2),
                               **dict.fromkeys(CLASS_NAMES, 0.0)) for i, name in enumerate(names)])
    return archive, names, frame


def test_pixel_cache_preserves_every_view_target_key_and_rng(tmp_path, monkeypatch):
    from src.training_pixel_cache import build_cache, CachedStudyDataset
    archive, names, frame = images(tmp_path)
    directory = tmp_path / 'cache'
    report = build_cache(archive, names, directory, size=32, workers=2)
    assert report['status'] == 'complete' and report['parity_images'] == len(names)
    monkeypatch.setenv('CHEST_PIXEL_CACHE', str(directory))
    transform = build_transforms(32, normalization='imagenet')
    original = StudyDataset(frame, archive, transform)
    cached = CachedStudyDataset(frame, archive, transform)
    before = torch.get_rng_state().clone()
    for i in range(len(original)):
        a, b = original[i], cached[i]
        assert a[2] == b[2]
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert torch.equal(before, torch.get_rng_state())


def test_pixel_cache_rejects_augmentation_partial_cache_and_changed_source(tmp_path, monkeypatch):
    from src.training_pixel_cache import build_cache, CachedStudyDataset
    archive, names, frame = images(tmp_path)
    directory = tmp_path / 'cache'
    build_cache(archive, names, directory, size=32, workers=1)
    monkeypatch.setenv('CHEST_PIXEL_CACHE', str(directory))
    with pytest.raises(ValueError, match='deterministic'):
        CachedStudyDataset(frame, archive, build_transforms(32, train=True, normalization='imagenet'))
    with pytest.raises(ValueError, match='all views'):
        CachedStudyDataset(frame, archive, build_transforms(32, normalization='imagenet'), max_views=1)
    metadata = json.loads((directory / 'metadata.json').read_text())
    (directory / 'metadata.json').write_text(json.dumps({**metadata, 'status': 'building'}))
    with pytest.raises(ValueError, match='complete'):
        CachedStudyDataset(frame, archive, build_transforms(32, normalization='imagenet'))
    (directory / 'metadata.json').write_text(json.dumps(metadata))
    with archive.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='source'):
        CachedStudyDataset(frame, archive, build_transforms(32, normalization='imagenet'))


def test_cache_can_be_pickled_without_copying_pixel_array(tmp_path, monkeypatch):
    import pickle
    from src.training_pixel_cache import build_cache, CachedStudyDataset
    archive, names, frame = images(tmp_path)
    directory = tmp_path / 'cache'
    build_cache(archive, names, directory, size=32, workers=1)
    monkeypatch.setenv('CHEST_PIXEL_CACHE', str(directory))
    cached = CachedStudyDataset(frame, archive, build_transforms(32, normalization='imagenet'))
    first = cached[0][0]
    restored = pickle.loads(pickle.dumps(cached))
    assert torch.equal(first, restored[0][0])


def test_cached_loading_preserves_actual_cpu_updates_dropout_and_rng(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from torch.utils.data import DataLoader
    from src.data import collate_studies
    from src.train import train_epoch
    from src.training_pixel_cache import build_cache, CachedStudyDataset
    archive, names, frame = images(tmp_path)
    directory = tmp_path / 'cache'
    build_cache(archive, names, directory, size=32, workers=1)
    monkeypatch.setenv('CHEST_PIXEL_CACHE', str(directory))
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3)
            self.dropout = torch.nn.Dropout(.2)
            self.head = torch.nn.Linear(4, 10)
        def forward(self, images, groups, n):
            features = self.dropout(self.conv(images).mean((2, 3)))
            pooled = torch.stack([features[groups == i].mean(0) for i in range(n)])
            return self.head(pooled)
    results = []
    for dataset_type in (StudyDataset, CachedStudyDataset):
        torch.manual_seed(42)
        model = Model()
        dataset = dataset_type(frame, archive, build_transforms(32, normalization='imagenet'))
        loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=collate_studies)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        args = SimpleNamespace(no_amp=True, batch_size=1, accum_steps=2, grad_clip=1.)
        loss, updates = train_epoch(model, loader, torch.nn.BCEWithLogitsLoss(), optimizer,
            torch.amp.GradScaler('cuda', enabled=False), scheduler, None, torch.device('cpu'), args)
        results.append((loss, updates, {k: v.clone() for k, v in model.state_dict().items()},
                        torch.get_rng_state().clone(), scheduler.state_dict()))
    a, b = results
    assert a[:2] == b[:2] and a[1] == 1
    assert all(torch.equal(a[2][k], b[2][k]) for k in a[2])
    assert torch.equal(a[3], b[3]) and a[4] == b[4]
