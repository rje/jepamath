"""Set encoder and symmetric correspondence objective shared by visual quantity lessons."""
import torch
from torch import nn
from torch.nn import functional as F


class Comparator(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.object_net = nn.Sequential(
            nn.Linear(384, 96), nn.GELU(), nn.Linear(96, 48)
        )
        self.set_net = nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, x, valid):
        pooled = (self.object_net(x) * valid[..., None]).sum(-2)
        if self.mode == "mean":
            pooled = pooled / valid.sum(-1, keepdim=True).clamp_min(1)
        return F.normalize(self.set_net(pooled), dim=-1)


def symmetric_loss(embeddings, swaps):
    start, end = embeddings.split(2, dim=1)
    logits = (start @ end.transpose(1, 2)) / 0.07
    labels = torch.arange(2, device=start.device) ^ swaps.long()[:, None]
    return (
        F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        + F.cross_entropy(logits.transpose(1, 2).reshape(-1, 2), labels.flatten())
    ) / 2
