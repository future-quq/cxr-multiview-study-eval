"""Numerically stable BCE/ASL; class weighting is optional and capped."""
import torch
from torch import nn
from torch.nn import functional as F


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, pos_weight=None,
                 detach_focal_weight=False):
        super().__init__()
        if gamma_neg < 0 or gamma_pos < 0 or not 0 <= clip < 1:
            raise ValueError("ASL gamma 必须非负，clip 必须位于 [0, 1)")
        self.gamma_neg, self.gamma_pos, self.clip = gamma_neg, gamma_pos, clip
        # The upstream training recipe detaches focal weights. Keep the v1.1
        # behavior by default, and expose that choice for a controlled experiment.
        self.detach_focal_weight = bool(detach_focal_weight)
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits, targets):
        # float32 log/exp under AMP avoids underflow for very confident negatives.
        logits, targets = logits.float(), targets.float()
        positive = logits.sigmoid()
        negative = (1 - positive + self.clip).clamp(max=1)
        positive_focus = (1 - positive).pow(self.gamma_pos)
        negative_focus = (1 - negative).pow(self.gamma_neg)
        if self.detach_focal_weight:
            positive_focus = positive_focus.detach()
            negative_focus = negative_focus.detach()
        pos_log = F.logsigmoid(logits) * positive_focus
        if self.pos_weight is not None:
            pos_log = pos_log * self.pos_weight
        neg_log = (F.logsigmoid(-logits) if self.clip == 0
                   else negative.clamp_min(1e-8).log()) * negative_focus
        return -(targets * pos_log + (1 - targets) * neg_log).mean()


def positive_weights(targets, cap=10.0):
    positives = targets.sum(0).clamp_min(1)
    return ((len(targets) - positives) / positives).clamp(min=1, max=cap).sqrt()


def build_loss(name="bce", pos_weight=None, gamma_neg=4.0, clip=0.05,
               gamma_pos=0.0, detach_focal_weight=False):
    if name == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if name == "asl":
        return AsymmetricLoss(gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=clip,
                              pos_weight=pos_weight, detach_focal_weight=detach_focal_weight)
    raise ValueError(f"未知损失: {name}")
