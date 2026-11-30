"""Cross physical material changes with a controlled gap on the same cylinders."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from appearance.frames import visibility
from cylinder_spacing.render import geometry
from inventory_material.exact import render_stocks
from inventory_static.render import Reject, box_tokens, hopper_px
from material_lesson.render import FRESH_OBJECTS, FRESH_TRAYS
from palette_transfer.render import capture, settings


def layout(seed, cell):
    base, far, near, radii, neighbor = geometry(seed, cell)
    bases = settings(base, seed, FRESH_OBJECTS, FRESH_TRAYS)
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    empty = np.stack([render_stocks(b, 0.018, [[]], "cylinder")[0][0] for b in bases])
    frames, refs, gaps, cores = [], [], [], []
    for n in (5, 6):
        for close, pos in enumerate((far, near)):
            parts = [
                (p, np.repeat(rad, 2))
                for p, rad in zip(pos[:n], radii[:n], strict=True)
            ]
            images, truth, core, _ = capture(bases, "cylinder", parts, empty, keep)
            distances = []
            for im, bg, m in zip(images, empty, truth, strict=True):
                if visibility(im, bg, m, keep) != (n, n, True):
                    raise Reject("unresolved grayscale reference")
                points = [np.argwhere(x) for x in m]
                trees = [cKDTree(v) for v in points]
                gap, a, b = min(
                    (float(trees[i].query(points[j])[0].min()), i, j)
                    for i in range(n)
                    for j in range(i + 1, n)
                )
                if (close and (gap > 3 or (a, b) != (0, neighbor))) or (
                    not close and gap < 5
                ):
                    raise Reject("gap contrast")
                distances.append(gap)
            frames.append(images)
            refs.append(np.pad(truth, ((0, 0), (0, 6 - n), (0, 0), (0, 0))))
            gaps.append(distances)
            cores.append(core)
    for i in (0, 2):
        if not np.array_equal(refs[i][:, 1:], refs[i + 1][:, 1:]):
            raise Reject("unrelated footprint moved")
        diff = abs(frames[i].astype(np.int16) - frames[i + 1]).max(-1) > 10
        if (diff & ~(refs[i][:, 0] | refs[i + 1][:, 0])).any():
            raise Reject("unrelated pixels changed")
    for i in (0, 1):
        if not np.array_equal(refs[i][:, :5], refs[i + 2][:, :5]):
            raise Reject("sixth object perturbed first five")
    return dict(
        frames=np.stack(frames, axis=1),
        reference=np.stack(refs, axis=1),
        box=box,
        ring=ring,
        hopper=hopper,
    ), dict(
        seed=seed, neighbor=neighbor, minimum_core=min(cores), gaps=gaps, pair=seed % 4
    )


def run(root, base, cell, per_pair):
    folder = root / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows, rejected, counts = [], Counter(), Counter()
    for i in range(5000):
        seed = base + 10000 * cell + i
        if counts[seed % 4] == per_pair:
            continue
        try:
            data, row = layout(seed, cell)
        except Reject as e:
            rejected[str(e)] += 1
            continue
        np.savez_compressed(folder / f"{seed}.npz", **data)
        rows.append(row)
        counts[seed % 4] += 1
        if len(rows) == 4 * per_pair:
            break
    assert len(rows) == 4 * per_pair
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejections=rejected))
    )
    print(cell, len(rows), rejected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("base", "cell", "per_pair"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
