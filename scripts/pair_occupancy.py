"""Compare occupied-versus-unchanged preferences of real addition and return movies, grouped by layout and site."""

import numpy as np
from site_choice_score import wins


def measures(dist):
    d = np.asarray(dist)
    if d.shape != (256, 3, 3) or not np.isfinite(d).all():
        raise ValueError("Expected finite, paired three-route layout scores")
    destinations = np.array([1, 2])
    # Each destination uses identical unchanged/occupied candidates for both queries.
    incoming = d[:, destinations, 0] - d[:, destinations, destinations]
    returned = d[:, 0, 0, None] - d[:, 0, destinations]
    a, r = wins(incoming), wins(returned)
    cells = {
        "both_correct": a * (1 - r),
        "both_choose_added": a * r,
        "both_choose_unchanged": (1 - a) * (1 - r),
        "reversed": (1 - a) * r,
    }
    if not np.allclose(sum(cells.values()), 1):
        raise ValueError("Outcome accounting failed")
    cells["incoming_ranks_higher"] = wins(incoming - returned)
    return {k: v.mean(1) for k, v in cells.items()}
