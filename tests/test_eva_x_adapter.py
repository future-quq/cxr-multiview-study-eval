"""EVA-X integration: all-view gradients, checkpoint reload and strict weights."""
import torch
from torch import nn
import pytest

from src import eva_x_adapter as eva
from src.labels import CLASS_NAMES


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 384, 1)

    def forward(self, x):
        return self.conv(x).mean((2, 3))


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setattr(eva, 'make_encoder', lambda pretrained: TinyEncoder())
    return eva.build_eva_model()


def test_all_views_are_used_and_encoder_receives_gradients(adapter):
    adapter.eval()
    images = torch.randn(4, 3, 8, 8)
    groups = torch.tensor([0, 0, 0, 1])
    actual = adapter(images, groups, 2)
    per_image = adapter(images)
    expected = torch.stack([per_image[:3].mean(0), per_image[3]])
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    grad = adapter.encoder.conv.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    perm = torch.tensor([3, 2, 0, 1])
    torch.testing.assert_close(adapter(images[perm], groups[perm], 2), actual)


def test_checkpoint_rebuild_does_not_need_pretrained_source(adapter, monkeypatch):
    adapter.eval()
    images = torch.randn(3, 3, 8, 8)
    checkpoint = dict(format_version=2, classes=CLASS_NAMES, model=adapter.model_spec(),
                      state_dict=adapter.state_dict())
    def encoder(pretrained):
        assert not pretrained
        return TinyEncoder()
    monkeypatch.setattr(eva, 'make_encoder', encoder)
    rebuilt = eva.restore_eva_model(checkpoint).eval()
    torch.testing.assert_close(rebuilt(images), adapter(images), rtol=0, atol=0)
    checkpoint['classes'] = list(reversed(CLASS_NAMES))
    with pytest.raises(ValueError, match='class'):
        eva.restore_eva_model(checkpoint)


def test_incomplete_or_extra_encoder_weights_rejected():
    encoder = TinyEncoder()
    state = encoder.state_dict()
    eva.load_encoder_state(encoder, state)
    with pytest.raises(ValueError, match='Missing'):
        eva.load_encoder_state(encoder, {'conv.bias': state['conv.bias']})
    with pytest.raises(ValueError, match='Unexpected'):
        eva.load_encoder_state(encoder, {**state, 'decoder.weight': torch.zeros(1)})


def test_unregistered_pooling_rejected():
    with pytest.raises(ValueError):
        eva.build_eva_model(pooling='attention')
