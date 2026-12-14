"""Independent gradient checks for the optional ASL experiment and B0 export."""
import pytest
import torch

from src.io_utils import checkpoint_payload
from src.losses import AsymmetricLoss
from src.model import build_model, build_model_from_ckpt


@pytest.mark.parametrize("gamma_pos", [0.0, 1.0])
@pytest.mark.parametrize("detach", [False, True])
def test_asl_matches_analytic_binary_gradient(gamma_pos, detach):
    x = torch.tensor([[-4., -2., 0.4, 1., 4.], [4., 1., 0.4, -2., -4.]], requires_grad=True)
    y = torch.tensor([[0., 1., 0., 1., 0.], [1., 0., 1., 0., 1.]])
    loss = AsymmetricLoss(gamma_pos=gamma_pos, detach_focal_weight=detach)(x, y)
    loss.backward()

    # Derive dL/dz directly in float64; this does not reuse the loss graph.
    p = x.detach().double().sigmoid()
    q = (1 - p + 0.05).clamp(max=1)
    positive_weight = (1 - p).pow(gamma_pos)
    negative_weight = (1 - q).pow(4)
    positive_grad = positive_weight * (p - 1)
    negative_grad = negative_weight * p * (1 - p) / q
    if not detach:
        positive_grad += gamma_pos * p * positive_weight * p.log()
        negative_grad -= 4 * (1 - q).pow(3) * p * (1 - p) * q.log()
    expected = (y.double() * positive_grad + (1 - y.double()) * negative_grad) / x.numel()
    assert torch.allclose(x.grad.double(), expected, atol=2e-7, rtol=2e-5)


def test_detaching_preserves_loss_value_and_changes_gradient():
    a = torch.tensor([[0.2, 1.4, -0.8]], requires_grad=True)
    b = a.detach().clone().requires_grad_()
    target = torch.tensor([[0., 1., 0.]])
    first = AsymmetricLoss()(a, target)
    second = AsymmetricLoss(detach_focal_weight=True)(b, target)
    first.backward()
    second.backward()
    assert torch.equal(first, second)
    assert not torch.allclose(a.grad, b.grad)


def test_asl_does_not_change_outer_gradient_context():
    with torch.no_grad():
        result = AsymmetricLoss(detach_focal_weight=True)(torch.zeros(2, 10), torch.zeros(2, 10))
        assert not result.requires_grad and not torch.is_grad_enabled()
    assert torch.is_grad_enabled()


@pytest.mark.parametrize("detach", [False, True])
def test_asl_extreme_logits_have_finite_gradients(detach):
    logits = torch.tensor([[100., -100., 0.]], requires_grad=True)
    loss = AsymmetricLoss(gamma_pos=1, detach_focal_weight=detach)(logits, torch.tensor([[0., 1., 0.]]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_legacy_asl_defaults_preserve_value_and_gradient():
    a = torch.tensor([[-3., 0.2, 2.]], requires_grad=True)
    b = a.detach().clone().requires_grad_()
    y = torch.tensor([[1., 0., 1.]])
    p = a.sigmoid()
    q = (1 - p + 0.05).clamp(max=1)
    old = -(y * torch.nn.functional.logsigmoid(a)
            + (1 - y) * q.clamp_min(1e-8).log() * (1 - q).pow(4)).mean()
    new = AsymmetricLoss()(b, y)
    old.backward()
    new.backward()
    assert torch.equal(old, new) and torch.equal(a.grad, b.grad)


def test_b0_backward_and_checkpoint_roundtrip():
    model = build_model("efficientnet_b0", "mean", dropout=0)
    images, groups = torch.randn(3, 3, 64, 64), torch.tensor([0, 0, 1])
    loss = torch.nn.BCEWithLogitsLoss()(model(images, groups, 2), torch.zeros(2, 10))
    loss.backward()
    assert model.encoder[0][0].weight.grad is not None
    model.eval()
    checkpoint = checkpoint_payload(model, {"img_size": 64}, {}, {}, 0, "raw")
    restored = build_model_from_ckpt(checkpoint).eval()
    with torch.no_grad():
        assert torch.equal(model(images, groups, 2), restored(images, groups, 2))
