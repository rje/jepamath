"""Compare local grayscale and color contrast on the same small object pixels."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from appearance.frames import luma
from inventory_static.model import read
from motion_grouping.analyze import describe


def local_scores(frame):
    offsets = [
        (-5, 0),
        (-5, 2),
        (-4, 4),
        (-2, 5),
        (0, 5),
        (2, 5),
        (4, 4),
        (5, 2),
        (5, 0),
        (5, -2),
        (4, -4),
        (2, -5),
        (0, -5),
        (-2, -5),
        (-4, -4),
        (-5, -2),
    ]
    im = np.concatenate((frame, luma(frame)[..., None]), axis=-1).astype(np.int16)
    pad = np.pad(im, ((5, 5), (5, 5), (0, 0)), mode="edge")
    around = np.stack(
        [pad[5 + y : 5 + y + 128, 5 + x : 5 + x + 128] for y, x in offsets]
    )
    median = np.median(around, axis=0)
    residual = abs(im - median)
    return np.stack((residual[..., 3], residual[..., :3].max(-1)))


def run(paint, scene, out):
    a = []
    blanks = []
    for f in sorted(paint.glob("cell-*/manifest.json")):
        for sid in read(f):
            with (
                np.load(f.parent / f"{sid}.npz") as z,
                np.load(scene / f.parent.name / f"{sid}.npz") as orig,
            ):
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                blanks.append(
                    np.quantile(local_scores(orig["empty"])[:, keep], 0.99, axis=1)
                )
                focus = z["ref"][1].any(0)
                ring = (
                    binary_dilation(focus, iterations=5)
                    & ~binary_dilation(focus, iterations=1)
                    & ~orig["objects"][1, :-1].any(0)
                    & keep
                )
                assert ring.any()
                row = []
                for j in np.argsort(z["contrast"][1]):
                    r = local_scores(z["images"][1, j])
                    m = r[:, focus, None] - r[:, None, ring].reshape(2, 1, -1)
                    row.append(
                        np.stack(
                            (
                                (m > 0).mean((1, 2)) + 0.5 * (m == 0).mean((1, 2)),
                                r[:, focus].mean(1),
                            )
                        )
                    )
                a.append(row)
    a = np.asarray(a)
    assert a.shape == (128, 2, 2, 2)
    draws = np.concatenate(
        [
            np.random.default_rng(30128 + c).integers(32 * c, 32 * (c + 1), (10000, 32))
            for c in range(4)
        ],
        axis=1,
    )
    res = {}
    for j, k in enumerate(("low", "high")):
        res[k] = {}
        for m, name in enumerate(("pixel_auc", "mean_focal_residual")):
            raw = a[:, j, m, :]
            res[k][name] = {
                mode: describe(v, draws)
                for mode, v in (
                    ("luma", raw[:, 0]),
                    ("rgb", raw[:, 1]),
                    ("difference", raw[:, 1] - raw[:, 0]),
                )
            }
    res["blank_99th_percentile"] = {
        k: describe(v, draws)
        for k, v in zip(("luma", "rgb"), np.asarray(blanks).T, strict=True)
    }
    out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
    print(res["low"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("paint", "scene", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
