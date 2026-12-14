"""Isolated EVA-X-S adapter; upstream source and licenses in third_party/eva_x.

The original training/deployment factories remain unchanged. Pretrained loading
requires the pinned public MIM weights; deployment reconstructs from saved state.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .distillation import sha256_file
from .labels import CLASS_NAMES
from .model import StudyClassifier

ROOT = Path(__file__).resolve().parents[1]
ARCH = 'eva_x_small_320'
VENDOR = ROOT / 'third_party/eva_x'
SOURCE = ROOT / 'outputs/eva_x_source_v1/eva_x_small_patch16_merged520k_mim.pt'
SOURCE_SHA256 = '135d70a6988b5aacfe4848e1c2a0d524b2c076536fcaccdce88b636d302316c2'


def upstream():
    dependency_path = VENDOR / 'python_deps'
    if dependency_path.exists() and str(dependency_path) not in sys.path:
        sys.path.insert(0, str(dependency_path))
    import timm  # noqa: F401
    spec = importlib.util.spec_from_file_location('_chest_upstream_eva_x', VENDOR / 'eva_x.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpointed_features(self, images):
    """Same upstream operations, recomputing blocks only during training."""
    x = self.patch_embed(images)
    x, rope = self._pos_embed(x)
    for block in self.blocks:
        if self.training and self.grad_checkpointing:
            x = checkpoint(block, x, rope=rope, use_reentrant=False)
        else:
            x = block(x, rope=rope)
    return self.norm(x)


def load_encoder_state(encoder, state):
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    if missing:
        raise ValueError(f'Missing pretrained encoder keys: {missing}')
    if unexpected:
        raise ValueError(f'Unexpected pretrained encoder keys: {unexpected}')
    if not all(torch.isfinite(t).all() for t in state.values() if t.is_floating_point()):
        raise ValueError('Nonfinite pretrained encoder tensor')


def make_encoder(pretrained):
    import os
    from types import MethodType
    module = upstream()
    encoder = module.EVA_X(img_size=320, patch_size=16, embed_dim=384, depth=12,
                           num_heads=6, mlp_ratio=4 * 2 / 3, swiglu_mlp=True,
                           use_rot_pos_emb=True, ref_feat_shape=(14, 14), num_classes=0)
    encoder.forward_features = MethodType(checkpointed_features, encoder)
    encoder.set_grad_checkpointing(os.environ.get('CHEST_EVA_CHECKPOINTING', '0') == '1')
    if pretrained:
        if sha256_file(SOURCE) != SOURCE_SHA256:
            raise ValueError('EVA-X pretrained source SHA256 mismatch')
        # The upstream DeepSpeed checkpoint includes NumPy scalar metadata.
        # Allow only these scalar types; never enable general pickle loading.
        allowed = [np.dtype, (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
                   np.dtypes.Float64DType]
        with torch.serialization.safe_globals(allowed):
            original = torch.load(SOURCE, map_location='cpu', weights_only=True)
        load_encoder_state(encoder, module.checkpoint_filter_fn(original, encoder))
    return encoder


class EvaStudyClassifier(StudyClassifier):
    def __init__(self, dropout=0.2, pretrained=False):
        nn.Module.__init__(self)
        self.arch, self.pooling, self.dropout = ARCH, 'mean', float(dropout)
        self.spatial_pooling, self.lse_gamma = 'avg', 1.0
        self.encoder = make_encoder(pretrained)
        self.projection = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 256), nn.GELU())
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(256, 10)

    def encode_images(self, images):
        return self.projection(self.encoder(images))


def build_eva_model(arch=ARCH, pooling='mean', dropout=0.2, pretrained=False,
                    spatial_pooling='avg', lse_gamma=1.0):
    if arch != ARCH or pooling != 'mean' or spatial_pooling != 'avg' or lse_gamma != 1.0:
        raise ValueError('EVA-X experiment requires its registered mean/avg model specification')
    return EvaStudyClassifier(dropout, pretrained)


def restore_eva_model(state):
    if state.get('format_version') != 2 or state.get('classes') != CLASS_NAMES:
        raise ValueError('EVA-X checkpoint format or class order mismatch')
    model = build_eva_model(**state['model'])
    model.load_state_dict(state['state_dict'], strict=True)
    return model


def configure_eva_training():
    """Install factories only in an EVA-X launcher process."""
    import os
    from . import train
    from .training_pixel_cache import CachedStudyDataset
    train.ARCHITECTURES = (*train.ARCHITECTURES, ARCH)
    train.build_model = build_eva_model
    train.StudyDataset = CachedStudyDataset
    original = train.configure_runtime
    def runtime():
        original()
        torch.set_num_threads(int(os.environ.get('CHEST_CPU_THREADS', '4')))
    train.configure_runtime = runtime
    return train
