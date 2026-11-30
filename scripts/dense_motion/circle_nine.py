"""Eight versus nine identical-shape cylinders at equal material, area, perimeter and extreme areas."""

import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from dense_motion.data import window
from dense_motion.material_nine import render, score, signature, summarize, verify_scene
from inventory_material.exact import render_stocks
from inventory_static.render import Reject, box_tokens, hopper_px, positions, scene


def make(sid, c, rank):
    rng = np.random.default_rng(sid)
    b = scene(sid, c)
    green = rank % 2 == 1
    color = (0.26, 0.90, 0.55, 1.0) if green else (0.95, 0.54, 0.12, 1.0)
    b = b.model_copy(
        update={"objects": [o.model_copy(update={"color": color}) for o in b.objects]}
    )
    box = box_tokens(b)
    hopper, ring = hopper_px(b, 128, 8)
    info = dict(box=box, hopper=hopper, ring=ring)
    keep = window(info)
    r = rng.uniform(0.029, 0.034)
    old_r = np.array([r, r])
    new_r = r * np.array([4 / 3, 1 / 3, 1 / 3])
    fixed = np.r_[r * 1.40, r * 0.31, rng.uniform(0.013, 0.019, 4)]
    assert np.isclose(old_r.sum(), new_r.sum()) and np.isclose(
        old_r @ old_r, new_r @ new_r
    )
    bounds = np.r_[fixed, np.maximum(np.r_[old_r, 0], new_r) + 0.008]
    xy = positions(rng, bounds, 0.125, np.array(b.scene.box.inner_size) / 2)
    residents = [(point, (rr, rr)) for point, rr in zip(xy[:6], fixed, strict=True)]
    empty = render_stocks(b, 0.018, [[]], "cylinder")[0][0]
    bank = {}
    for n, radii in ((2, old_r), (3, new_r)):
        for _ in range(3):
            variants = []
            for j in range(24):
                shift = rng.uniform(-0.006, 0.006, (n, 2))
                variants.append(
                    [(xy[6 + k] + shift[k], (rr, rr)) for k, rr in enumerate(radii)]
                )
            images = render_stocks(b, 0.018, variants, "cylinder")[0]
            for parts, im in zip(variants, images, strict=True):
                m = abs(im.astype(np.int16) - empty).max(-1) > 10
                if (m & ~keep).any() or label(m, np.ones((3, 3)))[1] != n:
                    continue
                sig = signature(m)
                if n == 2:
                    bank.setdefault(sig, parts)
                    continue
                if sig not in bank:
                    continue
                try:
                    before = residents + bank[sig]
                    after = residents + parts
                    x, y, ms = verify_scene(b, before, empty, keep, "cylinder")
                    a, e, ns = verify_scene(b, after, empty, keep, "cylinder")
                except Reject:
                    continue
                if ms != ns or not np.array_equal(y[:6], e[:6]):
                    continue
                ya = y.sum((1, 2))
                ea = e.sum((1, 2))
                if ya.min() != ea.min() or ya.max() != ea.max():
                    continue
                volume = [
                    sum(np.pi * dim[0] ** 2 * 0.018 for _, dim in stock)
                    for stock in (before, after)
                ]
                assert np.isclose(*volume, rtol=1e-13, atol=0)
                return dict(
                    ims=np.stack((x, a)), eight=y, nine=e, empty=empty, **info
                ), dict(
                    seed=sid,
                    green=green,
                    material=volume,
                    area_perimeter=ms,
                    extreme_areas=[int(ya.min()), int(ya.max())],
                )
    raise Reject("no matched signature and extreme areas")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summarize(a.root)
    else:
        render(a.root, a.cell, generator=make, stream=383)
        score(a.root, a.cell)
