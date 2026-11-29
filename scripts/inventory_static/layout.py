"""Index the paired A/B/C/D conditions. Identical images are encoded only once."""

import numpy as np


def indices():
    keys = []

    def slot(key):
        if key not in keys:
            keys.append(key)
        return keys.index(key)

    banks = np.empty((2, 4, 4), int)
    queries = np.empty(
        (4, 2, 4, 4), int
    )  # condition, truth, query setting, true-bank setting
    for c, k, j in np.ndindex(banks.shape):
        banks[c, k, j] = slot((c, k, k, j + 1))
    for mode, c, j, k in np.ndindex(queries.shape):
        centers = 4 + j if mode in (1, 3) else k
        stock = 4 + j if mode in (2, 3) else k
        queries[mode, c, j, k] = slot((c, centers, stock, 0))
    return keys, banks, queries


def contrasts(d):
    """Distance [condition,truth,query setting,true setting,bank count,bank setting]."""
    _, truth, j, k, l = np.indices((4, 2, 4, 4, 4))
    mode = np.arange(4)[:, None, None, None, None]
    anchor = np.where(truth == 0, k, l)
    return d[mode, truth, j, anchor, 1, l] - d[mode, truth, j, anchor, 0, k]
