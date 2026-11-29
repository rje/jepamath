"""Check if one shape statistic predicts the visible count bank after matching total material."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from visible_number_items import STRUCTURE, sets
from visible_number_results import choices


def second_elongation(mask):
    regions, n = label(mask, STRUCTURE)
    lengths = []
    for i in range(1, n + 1):
        coords = np.argwhere(regions == i)
        if len(coords) < 3:
            continue
        # Add the within-pixel variance of a unit square to the covariance of pixel centers.
        eig = np.linalg.eigvalsh(np.cov(coords.T, bias=True)) + 1 / 12
        lengths.append(np.sqrt(eig[1] / eig[0]))
    return sorted(lengths, reverse=True)[1] if len(lengths) > 1 else 1.0


def analyze(root):
    data = []
    for c in range(4):
        source = root / f"cell-{c}/manifest.json"
        for r in json.loads(source.read_text())["rows"]:
            p = root / r["file"]
            if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError("Changed visible pilot")
            with np.load(p) as z:
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                frames = z["images"].reshape(20, 4, 128, 128, 3)[:, -1]
                shapes = (
                    np.abs(frames.astype(np.int16) - z["empty"][-1]).max(-1) > 10
                ) & keep
                arr = []
                for info, mask in zip(r["observations"], shapes, strict=True):
                    dims = sets(info["family"], info["lower"], info["length_m"])[
                        info["count"] - info["lower"]
                    ]
                    ratios = np.max(dims, axis=1) / np.min(dims, axis=1)
                    arr.append(
                        [sorted(ratios, reverse=True)[1], second_elongation(mask)]
                    )
                data.append(arr)
    values = np.asarray(data).reshape(16, 2, 10, 2)
    answer = {}
    for i, feature in enumerate(
        ("physical_second_aspect_ratio", "rgb_second_aspect_ratio")
    ):
        v = values[..., i]
        answer[feature] = choices(np.abs(v[:, :, :2, None] - v[:, :, None, 2:]))
    return dict(
        layouts=16,
        displays=320,
        method="Each display is described by its second most elongated component. Compare this single value to four separate bank values per class using mean absolute distance.",
        post_hoc=True,
        controls=answer,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pilot", type=Path)
    print(json.dumps(analyze(p.parse_args().pilot), indent=2, allow_nan=False))
