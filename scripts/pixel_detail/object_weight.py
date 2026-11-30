"""Give each motion mask equal foreground mass within its own training image."""

import numpy as np
import torch
from torch.nn import functional as F


def foreground_weights(masks):
    masks = np.asarray(masks, dtype=bool)
    sizes = masks.sum((1, 2))
    assert (sizes > 0).all() and not (masks.sum(0) > 1).any()
    weights = np.ones(masks.shape[1:], dtype=np.float32)
    for mask, size in zip(masks, sizes, strict=True):
        weights[mask] = sizes.mean() / size
    assert np.isclose(weights[masks.any(0)].sum(), sizes.sum())
    return weights


def weighted_loss(logits, target, foreground):
    # Channel one is the center heat map; keep its existing loss untouched.
    w = torch.stack((foreground, torch.ones_like(foreground)), 1)
    p = logits.sigmoid()
    dice = (2 * (w * p * target).sum((2, 3)) + 1) / ((w * (p + target)).sum((2, 3)) + 1)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (1 - dice).mean() + 0.25 * (w * bce).mean()
