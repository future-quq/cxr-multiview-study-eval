import json

import pytest
import torch

from src.augmented_pixel_cache import AugmentedCachedStudyDataset, cached_dataset
from src.data import StudyDataset
from src.train import parse_args
from src.training_pixel_cache import build_cache, CachedStudyDataset
from src.transforms import build_transforms
from test_training_pixel_cache import images


def test_augmented_cache_matches_original_pixels_labels_keys_and_random_draws(tmp_path, monkeypatch):
    archive, names, frame = images(tmp_path)
    build_cache(archive, names, tmp_path/'cache', size=32, workers=1)
    monkeypatch.setenv('CHEST_PIXEL_CACHE', str(tmp_path/'cache'))
    transform = build_transforms(32, train=True, normalization='imagenet')
    original = StudyDataset(frame, archive, transform, max_views=0)
    cached = AugmentedCachedStudyDataset(frame, archive, transform)
    for index in range(len(original)):
        torch.manual_seed(171+index)
        expected = original[index]
        rng = torch.get_rng_state()
        torch.manual_seed(171+index)
        actual = cached[index]
        assert torch.equal(expected[0], actual[0])
        assert torch.equal(expected[1], actual[1]) and expected[2] == actual[2]
        assert torch.equal(rng, torch.get_rng_state())
    torch.manual_seed(13)
    first = cached[0][0]
    assert not torch.equal(first, cached[0][0])


def test_validation_dispatch_keeps_deterministic_cache(tmp_path, monkeypatch):
    archive, names, frame = images(tmp_path)
    build_cache(archive, names, tmp_path/'cache', size=32, workers=1)
    monkeypatch.setenv('CHEST_PIXEL_CACHE', str(tmp_path/'cache'))
    validation = cached_dataset(frame, archive, build_transforms(32, normalization='imagenet'))
    assert type(validation) is CachedStudyDataset
    assert torch.equal(validation[0][0], validation[0][0])
    with pytest.raises(ValueError, match='all views'):
        AugmentedCachedStudyDataset(frame, archive, build_transforms(32, train=True), max_views=1)
    with pytest.raises(ValueError, match='mild_v1'):
        AugmentedCachedStudyDataset(frame, archive, build_transforms(32, train=True, hflip=.5))


def test_cli_augmentation_is_explicit_and_keeps_teacher_all_views():
    assert parse_args([]).student_augmentation == 'none'
    args = parse_args(['--student-augmentation', 'mild', '--distill-alpha', '.3',
                       '--distill-cache', 'clean_targets.csv'])
    assert args.deterministic_training and args.student_augmentation == 'mild'
    with pytest.raises(SystemExit):
        parse_args(['--student-augmentation', 'mild'])


def test_invalid_json_augmentation_rejected(tmp_path):
    config = tmp_path/'config.json'
    config.write_text(json.dumps({'student_augmentation': 'bad'}))
    with pytest.raises(SystemExit):
        parse_args(['--config', str(config)])


def test_augmented_training_resumes_exactly_and_rejects_changed_policy(tmp_path, monkeypatch):
    from torch import nn
    from src import train
    from src.io_utils import load_checkpoint
    from scripts.make_synthetic import make_dataset
    from scripts.prepare_data import main as prepare
    class SmallModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Conv2d(3, 4, 3)
            self.dropout = nn.Dropout(.2)
            self.head = nn.Linear(4, 10)
        def model_spec(self):
            return dict(arch='resnet18', pooling='mean', dropout=.2)
        def encode_images(self, images):
            return self.dropout(self.encoder(images).mean((2, 3)))
        def pool_features(self, features, groups, count):
            return self.head(torch.stack([features[groups == i].mean(0) for i in range(count)]))
        def forward(self, images, groups, count):
            return self.pool_features(self.encode_images(images), groups, count)
    monkeypatch.setattr(train, 'build_model', lambda *a, **kw: SmallModel())
    raw, manifests = tmp_path/'raw', tmp_path/'manifests'
    root = make_dataset(raw, n_train=20, n_val=10, n_test=2)
    prepare(['--images', str(root), '--train-csv', str(raw/'train.csv'),
             '--val-csv', str(raw/'val.csv'), '--test-csv', str(raw/'test.csv'), '--out', str(manifests)])
    common = ['--train-csv', str(manifests/'train.csv'), '--val-csv', str(manifests/'val.csv'),
              '--arch', 'resnet18', '--img-size', '32', '--batch-size', '4', '--accum-steps', '2',
              '--epochs', '2', '--warmup-epochs', '0', '--device', 'cpu', '--seed', '19',
              '--deterministic-training', '--student-augmentation', 'mild']
    full, resumed = tmp_path/'full', tmp_path/'resumed'
    train.main([*common, '--out', str(full)])
    train.main([*common, '--out', str(resumed), '--stop-after-epoch', '1'])
    recipe = (resumed/'config.json').read_bytes()
    with pytest.raises(ValueError, match='student_augmentation'):
        train.main([*common, '--out', str(resumed), '--resume', str(resumed/'last.pth'),
                    '--student-augmentation', 'none'])
    assert (resumed/'config.json').read_bytes() == recipe
    train.main([*common, '--out', str(resumed), '--resume', str(resumed/'last.pth')])
    a, b = load_checkpoint(full/'last.pth'), load_checkpoint(resumed/'last.pth')
    assert all(torch.equal(value, b['state_dict'][key]) for key, value in a['state_dict'].items())
    assert a['scheduler'] == b['scheduler'] and a['best_score'] == b['best_score']
