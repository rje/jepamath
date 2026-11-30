"""Split predicted regions only when one-pixel erosion reveals two substantial cores."""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects, label

CONNECT = np.ones((3, 3), bool)


def masks(fg, split=False):
    cc, n = label(fg, CONNECT)
    if not n:
        return np.zeros((0, *fg.shape), bool)
    out = []
    for idx, box in enumerate(find_objects(cc), 1):
        region = cc[box] == idx
        if region.sum() < 8:
            continue
        pieces = [region]
        if split:
            core, ncore = label(binary_erosion(region, structure=CONNECT), CONNECT)
            counts = np.bincount(core.ravel(), minlength=ncore + 1)
            ids = np.flatnonzero(counts[1:] >= 8) + 1
            if len(ids) > 1:
                core[~np.isin(core, ids)] = 0
                nearest = distance_transform_edt(
                    core == 0, return_distances=False, return_indices=True
                )
                assign = core[tuple(nearest)]
                pieces = [region & (assign == i) for i in ids]
        for piece in pieces:
            plane = np.zeros_like(fg, bool)
            plane[box] = piece
            out.append(plane)
    return np.asarray(out, bool).reshape(-1, *fg.shape)
