"""Partition predicted foreground by nearest center in predicted destination coordinates."""

import numpy as np


def assign(points, foreground, field=None):
    masks = np.zeros((len(points), *foreground.shape), bool)
    if not len(points):
        return masks
    y, x = np.where(foreground)
    if len(y) == 0:
        return masks
    coords = np.stack([x, y], axis=1).astype(np.float32)
    if field is not None:
        coords += field[:, y, x].T
    closest = np.argmin(
        ((coords[:, None, :] - points[None, :, :]) ** 2).sum(-1), axis=1
    )
    masks[closest, y, x] = True
    return masks
