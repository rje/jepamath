"""Render matched stocks crossing uneven material allocation with a single elongated rectangle."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_material.exact import render_stocks
from inventory_static.render import Reject, box_tokens, hopper_px
from motion_grouping.footprints import difference
from paired_emptying.film import initial_geometry


def build(sid, cell, n, stretch, share):
    base, xy, r, _ = initial_geometry(sid, cell, n)
    xy = xy - np.asarray(base.scene.box.center)
    rng = np.random.default_rng([sid, 330917])
    aspect = np.exp(rng.uniform(np.log(0.6), -np.log(0.6), n))
    order = np.argsort(r)
    small, large = order[0], order[-1]
    mid = order[n // 2]
    alt = aspect.copy()
    alt[mid] = stretch if rng.integers(2) else 1 / stretch
    a = np.pi * r * r
    new = a.copy()
    idx = order[1:-1]
    new[small] = 0.025 * a.sum()
    new[large] = share * a.sum()
    new[idx] *= (1 - share - 0.025) * a.sum() / a[idx].sum()
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    blank = render_stocks(base, 0.044, [[]], posed=True)[0][0]
    result = []
    truth = []
    geometry = []
    for allocation, shape in ((a, aspect), (new, aspect), (a, alt), (new, alt)):
        dims = (
            np.sqrt(allocation[:, None])
            / 2
            * np.stack((np.sqrt(shape), 1 / np.sqrt(shape)), axis=1)
        )
        assert np.isclose(4 * dims.prod(1).sum(), a.sum())
        parts = list(zip(xy, dims, strict=True))
        render = [parts] + [parts[:i] + parts[i + 1 :] for i in range(n)]
        imgs, _ = render_stocks(base, 0.044, render, "box", posed=True)
        m = np.stack([difference(imgs[0], im) for im in imgs[1:]])
        area = m.sum((1, 2))
        fg = difference(imgs[0], blank) & keep
        if (m & ~keep).any() or (m.sum(0) > 1).any() or area.min() < 8:
            raise Reject("clipped, small or overlapping")
        if not np.array_equal(m.any(0), fg) or label(fg, np.ones((3, 3)))[1] != n:
            raise Reject("unresolved footprints")
        ratio = []
        for plane in m:
            yy, xx = np.where(plane)
            u = np.ptp(xx) + 1
            v = np.ptp(yy) + 1
            ratio.append(max(u, v) / min(u, v))
        im = imgs[0].copy()
        im[~keep] = blank[~keep]
        result.append(im)
        truth.append(m)
        geometry.append(
            [
                float(area.max() / area.sum()),
                float(max(ratio)),
                float(area.min()),
                int(area.sum()),
            ]
        )
    return (
        dict(
            frames=result,
            reference=truth,
            empty=blank,
            box=box,
            hopper=hopper,
            ring=ring,
        ),
        geometry,
    )


def render(root, cell, bank, ranks, stretch, share):
    folder = root / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    reject = Counter()
    for rank in range(ranks):
        for n in (5, 6):
            for attempt in range(400):
                sid = (
                    bank * 1000000
                    + 200000 * cell
                    + 800 * (2 * rank + n - 5)
                    + 2 * attempt
                    + (rank + n) % 2
                )
                try:
                    data, geom = build(sid, cell, n, stretch, share)
                except Reject as e:
                    reject[str(e)] += 1
                    continue
                np.savez_compressed(folder / f"{sid}.npz", **data)
                rows.append(dict(seed=sid, count=n, rank=rank, geometry=geom))
                break
            else:
                raise RuntimeError((rank, n, reject))
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=reject, stretch=stretch, share=share))
        + "\n"
    )
    print(cell, len(rows), reject, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    p.add_argument("bank", type=int)
    p.add_argument("ranks", type=int)
    p.add_argument("--stretch", type=float, default=8.0)
    p.add_argument("--share", type=float, default=0.5)
    render(**vars(p.parse_args()))
