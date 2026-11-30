"""Motion footprints computed exclusively from observed RGB frames."""

import numpy as np


def difference(a, b):
    return np.abs(a.astype(np.int16) - b).max(-1) > 10


def motion_target(clip):
    return difference(clip[0], clip[4]) & difference(clip[0], clip[8])
