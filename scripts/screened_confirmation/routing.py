"""Same observed-suffix decision as the 71M open evaluation."""

import numpy as np


def moving(frames, hopper):
    """One decision per query on its observed RGB suffix, independent of candidates."""
    if (
        frames.dtype != np.uint8
        or frames.shape[1:] != (20, 128, 128, 3)
        or hopper.shape != (128, 128)
        or hopper.dtype != np.bool_
    ):
        raise ValueError(
            "Expected RGB uint8 20x128x128 windows and boolean hopper mask"
        )
    delta = np.abs(np.diff(frames[:, -3:].astype(np.int16), axis=1))
    return ((delta > 10).any(axis=(1, 4)) & ~hopper[None]).any(axis=(1, 2))
