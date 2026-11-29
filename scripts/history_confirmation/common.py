"""Canonical input colors and fixed layout inventories for 82M and 83M."""

import hashlib
from pathlib import Path
import numpy as np


def canonical(z, prefix=""):
    raw = z[prefix + "queries"]
    hopper = z[prefix + "hopper"]
    ring = z[prefix + "ring"]
    banks = z[prefix + "alternatives"]
    movies = raw.reshape(-1, *raw.shape[-4:])
    if (
        raw.dtype != np.uint8
        or banks.dtype != np.uint8
        or hopper.shape != (128, 128)
        or hopper.dtype != bool
        or ring.shape != hopper.shape
        or not ring.any()
        or (ring & hopper).any()
    ):
        raise ValueError("Invalid canonical reference")
    colors = np.median(movies[:, 0][:, ring], axis=1).astype(np.uint8)
    if not (colors == colors[0]).all():
        raise ValueError("Outcome-specific canonical hopper color")
    fill = colors[0]
    clean = raw.copy()
    clean[..., hopper, :] = fill
    bank = banks.copy()
    bank[..., hopper, :] = fill
    return dict(
        zip(
            (
                prefix + "queries",
                prefix + "alternatives",
                prefix + "hopper",
                prefix + "box",
                prefix + "ring",
            ),
            (clean, bank, hopper, z[prefix + "box"], ring),
        )
    ), fill


def verify_rows(rows, million):
    if (
        million not in (82, 83)
        or len(rows) != 256
        or len(set(x["seed"] for x in rows)) != 256
    ):
        raise ValueError("Wrong confirmation inventory")
    for c in range(4):
        for x in rows[64 * c : 64 * (c + 1)]:
            if (
                not million * 10**6 + c * 10**4
                <= x["seed"]
                < million * 10**6 + c * 10**4 + 640
            ):
                raise ValueError("Different held-out namespace")
            if "cell" in x and x["cell"] != c:
                raise ValueError("Wrong loaded-claw cell")
            if million == 83 and (
                x["start"] != 1 + c // 2 or x["hopper"] != ("left", "right")[c % 2]
            ):
                raise ValueError("Wrong physical cell")
    return [x["seed"] for x in rows]


def checksum(data):
    return hashlib.sha256(data).hexdigest()
