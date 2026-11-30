"""Decode one shared center from per-pixel displacement votes."""

import numpy as np
from scipy.ndimage import gaussian_filter

from instance_discovery.detect import peaks


def targets(masks):
    offsets = np.zeros((2, *masks.shape[1:]), np.float32)
    for mask in masks:
        y, x = np.where(mask)
        if not len(y):
            continue
        center = ((y - y.mean()) ** 2 + (x - x.mean()) ** 2).argmin()
        offsets[0, y, x] = x[center] - x
        offsets[1, y, x] = y[center] - y
    return offsets


def density(offset, foreground, keep):
    y, x = np.where(foreground & keep)
    dest_x = x + offset[0, y, x]
    dest_y = y + offset[1, y, x]
    ix = np.floor(dest_x).astype(int)
    iy = np.floor(dest_y).astype(int)
    dx = dest_x - ix
    dy = dest_y - iy
    mass = np.zeros(keep.shape, np.float32)
    for sx, wx in ((0, 1 - dx), (1, dx)):
        for sy, wy in ((0, 1 - dy), (1, dy)):
            xx = ix + sx
            yy = iy + sy
            ok = (xx >= 0) & (xx < keep.shape[1]) & (yy >= 0) & (yy < keep.shape[0])
            np.add.at(mass, (yy[ok], xx[ok]), (wx * wy)[ok])
    return gaussian_filter(mass, 1.5, mode="constant")


def proposals(offset, foreground, keep, threshold):
    return peaks(density(offset, foreground, keep), keep, threshold)
