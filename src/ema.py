"""EMA with early-update warmup and current BatchNorm statistics."""
import copy
import torch


class ModelEMA:
    def __init__(self, model, decay=0.999):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay 必须在 [0,1)")
        self.decay, self.updates = float(decay), 0
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        live = dict(model.named_parameters())
        for name, value in self.shadow.named_parameters():
            value.mul_(decay).add_(live[name].detach(), alpha=1 - decay)
        # Running BN estimates should not remain at initialization in short runs.
        live_buffers = dict(model.named_buffers())
        for name, value in self.shadow.named_buffers():
            value.copy_(live_buffers[name])

    def state_dict(self):
        return {"shadow": self.shadow.state_dict(), "updates": self.updates, "decay": self.decay}

    def load_state_dict(self, state):
        self.shadow.load_state_dict(state["shadow"])
        self.updates, self.decay = int(state["updates"]), float(state["decay"])
