import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src import ensemble_deployment as ensemble
from src.engine import forward_studies
from src.image_store import ImageStore
from src.transforms import build_transforms


class TinyModel(nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.bias = nn.Parameter(torch.full((10,), float(bias)))

    def encode_images(self, x):
        return x.mean((1, 2, 3))[:, None].expand(-1, 10)

    def pool_features(self, features, groups, count):
        sums = features.new_zeros((count, 10)).index_add_(0, groups, features)
        return sums / torch.bincount(groups, minlength=count)[:, None] + self.bias


class FakeStudent:
    def __init__(self, spec_path, image_root, device):
        self.spec_path = Path(spec_path)
        spec = json.loads(self.spec_path.read_text())
        self.kind = 'student'
        self.preprocess = dict(img_size=spec.get('size', 32), normalization='imagenet')
        self.transform = build_transforms(**self.preprocess)
        self.runtime_options = {'native_gray_resize': True}
        self.store = ImageStore(image_root)
        self.model = TinyModel(spec['bias']).eval().to(device)
        self.weight_bytes = spec.get('bytes', 100)
        self.weight_files = []

    def close(self):
        self.store.close()


def spec_files(tmp_path, first=None, second=None, weights=None):
    (tmp_path/'a.json').write_text(json.dumps({'bias': 3, **(first or {})}))
    (tmp_path/'b.json').write_text(json.dumps({'bias': -1, **(second or {})}))
    spec = tmp_path/'ensemble.json'
    spec.write_text(json.dumps(dict(kind='probability_ensemble', members=['a.json', 'b.json'],
                                    weights=weights if weights is not None else [.5, .5])))
    return spec


def test_shared_decode_matches_separate_probability_average(tmp_path, monkeypatch):
    monkeypatch.setattr(ensemble, 'StudyPredictor', FakeStudent)
    for i, value in enumerate([20, 120, 230]):
        Image.new('L', (13, 19), value).save(tmp_path/f'{i}.png')
    predictor = ensemble.ProbabilityEnsemble(spec_files(tmp_path), tmp_path, torch.device('cpu'))
    entries = [(('s1', 'v1'), ['0.png', '1.png']), (('s2', 'v2'), ['2.png'])]
    opens, original = [], predictor.store.open
    @contextmanager
    def counted(path):
        opens.append(path)
        with original(path) as image:
            yield image
    predictor.store.open = counted
    try:
        actual = predictor.predict(entries)
        assert opens == ['0.png', '1.png', '2.png']
        images = []
        for i in range(3):
            with Image.open(tmp_path/f'{i}.png') as image:
                images.append(predictor.transform(image.convert('RGB')))
        logits = [forward_studies(m.model, torch.stack(images), torch.tensor([0, 0, 1]), 2)
                  for m in predictor.members]
        expected = sum(x.sigmoid().detach().numpy() for x in logits)/2
        np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-8)
        assert np.max(np.abs(actual-((logits[0]+logits[1])/2).sigmoid().detach().numpy())) > .01
        with pytest.raises(ValueError, match='at least one image'):
            predictor.predict([(('s3', 'v3'), [])])
    finally:
        predictor.close()


@pytest.mark.parametrize('weights', [[.2, .2], [-.5, 1.5], [float('nan'), .5], [1]])
def test_reject_invalid_weights(tmp_path, weights):
    with pytest.raises(ValueError, match='weights'):
        ensemble.ProbabilityEnsemble(spec_files(tmp_path, weights=weights), tmp_path, torch.device('cpu'))


@pytest.mark.parametrize('second, message', [({'size': 64}, 'identical'),
                                           ({'bytes': 500_000_000}, 'Combined')])
def test_reject_incompatible_members(tmp_path, monkeypatch, second, message):
    monkeypatch.setattr(ensemble, 'StudyPredictor', FakeStudent)
    with pytest.raises(ValueError, match=message):
        ensemble.ProbabilityEnsemble(spec_files(tmp_path, second=second), tmp_path, torch.device('cpu'))
