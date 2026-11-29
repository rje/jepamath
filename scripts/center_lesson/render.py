"""The two resizing movies differ only in the group's endpoint centroid."""

import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from inventory_static.render import Reject
from resize_lesson.render import run, sizes


def packing(rng, radii):
    for _ in range(100):
        pts = rng.uniform(-0.085, 0.085, (len(radii), 2))
        pts -= pts.mean(0)
        if np.all(
            pdist(pts)
            > [
                radii[i] + radii[j] + 0.016
                for i in range(len(radii))
                for j in range(i + 1, len(radii))
            ]
        ):
            return pts
    return None


def paths(rng, n, inner):
    t = np.linspace(0, 1, 17)
    for _ in range(1000):
        r0, r1 = sizes(rng, n), sizes(rng, n)
        a = packing(rng, r0)
        b = packing(rng, r1)
        if a is None or b is None:
            continue
        _, order = linear_sum_assignment(cdist(a, b))
        b = b[order]
        r1 = r1[order]
        local = (1 - t[:, None, None]) * a + t[:, None, None] * b
        rr = (1 - t[:, None]) * r0 + t[:, None] * r1
        if any(
            np.any(
                pdist(z)
                < [r[i] + r[j] + 0.012 for i in range(n) for j in range(i + 1, n)]
            )
            for z, r in zip(local, rr)
        ):
            continue
        # Both end offsets are sampled from the same feasible rectangle for this trajectory.
        lo = (-inner + 0.004 + rr[:, :, None] - local).max((0, 1))
        hi = (inner - 0.004 - rr[:, :, None] - local).min((0, 1))
        lo = np.maximum(lo, -0.045)
        hi = np.minimum(hi, 0.045)
        if np.any(hi - lo < 0.040):
            continue
        start, end = rng.uniform(lo, hi, size=(2, 2))
        fixed = local + start
        shifted = local + (1 - t[:, None, None]) * start + t[:, None, None] * end
        shifted[0] = fixed[0]
        return (fixed, shifted), (rr, rr)
    raise Reject("paired independent geometry")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=int)
    p.add_argument("cell", type=int)
    p.add_argument("n", type=int)
    a = p.parse_args()
    run(a.root, a.base, a.cell, a.n, paths)
