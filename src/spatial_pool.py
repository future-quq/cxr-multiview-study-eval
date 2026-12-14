"""Parameter-free spatial pooling; independent normalized LSE implementation.

Method reference: JF CheXpert model/global_pool.py (see source ledger).
This pools locations inside one image, before the study-level view pooling.
"""
import math
import torch
from torch import nn

SPATIAL_POOLING_MODES = ("avg", "max", "lse")


class LogMeanExpPool(nn.Module):
    def __init__(self, gamma=1.0):
        super().__init__()
        self.gamma = float(gamma)
        if not math.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("LSE gamma 必须为有限正数")

    def forward(self, features):
        if features.ndim != 4 or min(features.shape[-2:]) < 1:
            raise ValueError("空间汇总需要非空 N×C×H×W 张量")
        # Preserve float64 for independent gradient checks; promote AMP inputs.
        values = features.float() if features.dtype in (torch.float16, torch.bfloat16) else features
        values = values.flatten(2)
        maximum = values.amax(-1, keepdim=True)
        normalized = (torch.logsumexp((values - maximum) * self.gamma, dim=-1, keepdim=True)
                      - math.log(values.shape[-1])) / self.gamma
        return (maximum + normalized).unsqueeze(-1)


def build_spatial_pool(name="avg", gamma=1.0):
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("LSE gamma 必须为有限正数")
    if name == "avg":
        return nn.AdaptiveAvgPool2d(1)
    if name == "max":
        return nn.AdaptiveMaxPool2d(1)
    if name == "lse":
        return LogMeanExpPool(gamma)
    raise ValueError(f"未知空间汇总方式: {name}")
