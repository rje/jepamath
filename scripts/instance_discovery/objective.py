"""Torch-only objective shared by foreground and center prediction heads."""
from torch.nn import functional as F


def detector_loss(logits, y):
    p = logits.sigmoid()
    dice = (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
    return (1 - dice).mean() + 0.25 * F.binary_cross_entropy_with_logits(logits, y)
