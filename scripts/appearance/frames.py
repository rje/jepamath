"""Luma-preserving camera intervention and independent grayscale visibility assessment."""

import numpy as np
from scipy.ndimage import label


def luma(frames):
    x = frames.astype(np.uint32)
    return ((54 * x[..., 0] + 183 * x[..., 1] + 19 * x[..., 2] + 128) // 256).astype(
        np.uint8
    )


def view(frames, condition):
    if condition == "color":
        return frames
    gray = np.broadcast_to(luma(frames)[..., None], frames.shape)
    if condition == "gray":
        return gray.copy()
    if condition == "half":
        return ((frames.astype(np.uint16) + gray + 1) // 2).astype(np.uint8)
    raise ValueError(condition)


def visibility(im, empty, truth, keep):
    fg = (abs(luma(im).astype(np.int16) - luma(empty)) > 10) & keep
    cc, _ = label(fg, np.ones((3, 3)))
    areas = np.bincount(cc.ravel())
    qualified = areas >= 8
    qualified[0] = False
    ids = np.flatnonzero(qualified)
    cores = np.array([(fg & obj).sum() for obj in truth], int)
    overlaps = [np.unique(cc[obj & fg]) for obj in truth]
    owners = [ix[qualified[ix]] for ix in overlaps]
    separate = all(len(row) == 1 for row in owners) and len(
        set(i for row in owners for i in row)
    ) == len(truth)
    return len(ids), int((cores >= 8).sum()), bool(separate and (cores >= 8).all())
