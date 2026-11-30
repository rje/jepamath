"""Render crossed shape and size interventions under the initial-stock camera."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_material.exact import render_stocks
from inventory_static.render import Reject, box_tokens, hopper_px
from motion_grouping.footprints import difference
from paired_emptying.film import initial_geometry


def build(sid, cell, n):
    base, xy, r, side = initial_geometry(sid, cell, n)
    xy = xy - np.asarray(base.scene.box.center)
    rng = np.random.default_rng([sid, 330917])
    aspect = np.exp(rng.uniform(np.log(0.6), -np.log(0.6), n))
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    blank = render_stocks(base, 0.044, [[]], posed=True)[0][0]
    result = []
    truth = []
    for shape in ("cylinder", "box"):
        dims = (
            np.repeat(r[:, None], 2, axis=1)
            if shape == "cylinder"
            else (np.sqrt(np.pi) / 2)
            * r[:, None]
            * np.stack((np.sqrt(aspect), 1 / np.sqrt(aspect)), axis=1)
        )
        area = np.pi * dims[:, 0] ** 2 if shape == "cylinder" else 4 * dims.prod(1)
        assert np.allclose(area, np.pi * r * r)
        for scale in (1.0, 0.75):
            parts = list(zip(xy, dims * scale, strict=True))
            rows = [parts] + [parts[:i] + parts[i + 1 :] for i in range(n)]
            imgs, ids = render_stocks(base, 0.044, rows, shape, posed=True)
            m = np.stack([difference(imgs[0], im) for im in imgs[1:]])
            fg = difference(imgs[0], blank) & keep
            if np.any(m & ~keep) or (m.sum(0) > 1).any() or m.sum((1, 2)).min() < 8:
                raise Reject("clipped, small or overlapping")
            if not np.array_equal(m.any(0), fg) or label(fg, np.ones((3, 3)))[1] != n:
                raise Reject("unresolved footprints")
            im = imgs[0].copy()
            im[~keep] = blank[~keep]
            result.append(im)
            truth.append(m)
    return dict(
        frames=result, reference=truth, empty=blank, box=box, hopper=hopper, ring=ring
    )


def render(root, cell):
    folder = root / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    reject = Counter()
    for rank in range(48):
        for n in (4, 5, 6):
            for attempt in range(300):
                sid = (
                    330000000
                    + 200000 * cell
                    + 600 * (rank * 3 + n - 4)
                    + 2 * attempt
                    + (rank + n) % 2
                )
                try:
                    data = build(sid, cell, n)
                except Reject as e:
                    reject[str(e)] += 1
                    continue
                np.savez_compressed(folder / f"{sid}.npz", **data)
                rows.append(dict(seed=sid, count=n, rank=rank))
                break
            else:
                raise RuntimeError((rank, n, reject))
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=reject)) + "\n"
    )
    print(cell, len(rows), reject, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    render(**vars(p.parse_args()))
