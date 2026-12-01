"""Predict local signed changes and learn how much of the prior inventory persists."""
import torch
from torch import nn
from torch.nn import functional as F


class ScalarMemory(nn.Module):
    def __init__(self, learned_retention):
        super().__init__()
        self.learned_retention = learned_retention
        self.motion = nn.Sequential(nn.Conv1d(3, 32, 5), nn.SiLU(),
                                    nn.Conv1d(32, 32, 3, dilation=2), nn.SiLU())
        self.update = nn.Conv1d(32, 2, 1)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)

    def steps(self, sequence):
        # The first observation is available at the beginning of each movie.
        x = F.pad(sequence.transpose(1, 2), (8, 0), mode='replicate')
        change, retention_logit = self.update(self.motion(x)).unbind(1)
        retention = 1 + .1 * retention_logit.tanh()
        return change, retention

    def forward(self, start, sequence):
        change, retention = self.steps(sequence)
        if not self.learned_retention:
            return start + change.sum(1)
        # q[t] = retention[t] * q[t-1] + change[t], evaluated in a parallel scan.
        suffix = retention.flip([1]).cumprod(1).flip([1])
        later = F.pad(suffix[:, 1:], (0, 1), value=1)
        return suffix[:, 0] * start + (later * change).sum(1)
