"""Hold six cylinders fixed except for one displacement that narrows a visible gap."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from inventory_material.exact import render_stocks, scene
from inventory_static.render import Reject, box_tokens, hopper_px


def render(base, xy, radii, n, keep):
    parts = [(p, np.repeat(v, 2)) for p, v in zip(xy[:n], radii[:n], strict=True)]
    images, segs = render_stocks(
        base,
        0.018,
        [parts] + [parts[:j] + parts[j + 1 :] for j in range(n)],
        "cylinder",
    )
    im = images[0]
    masks = abs(im.astype(np.int16) - images[1:]).max(-1) > 10
    if (
        (masks & ~keep).any()
        or masks.sum(0).max() > 1
        or label(masks.any(0), np.ones((3, 3)))[1] != n
    ):
        raise Reject("nonseparate footprints")
    seg = segs[0]
    seg = seg[:: seg.shape[0] // 128, :: seg.shape[1] // 128]
    core = min(int(((seg == j + 1) & keep).sum()) for j in range(n))
    if core < 8:
        raise Reject("core")
    points = [np.argwhere(m) for m in masks]
    trees = [cKDTree(p) for p in points]
    gaps = [
        (float(trees[i].query(points[j])[0].min()), i, j)
        for i in range(n)
        for j in range(i + 1, n)
    ]
    return im, masks, min(gaps), core


def geometry(seed, cell, count=6):
    rng = np.random.default_rng(seed)
    base = scene(seed, cell)
    inner = np.array(base.scene.box.inner_size) / 2
    radii = 2 / np.sqrt(np.pi) * rng.uniform(0.012, 0.023, 6)
    xy = np.array(
        [[-1.0, -1], [0, -1], [1, -1], [-1, 1], [0, 1], [1, 1]]
    ) * rng.uniform([0.083, 0.054], [0.100, 0.076], 2)
    xy += rng.uniform(-0.008, 0.008, (6, 2))
    if rng.integers(2):
        xy = xy[:, ::-1]
    xy *= rng.choice([-1, 1], 2)
    order = rng.permutation(6)
    xy = xy[order]
    if (abs(xy) + radii[:, None] + 0.006 >= inner).any():
        raise Reject("wall")
    # Leave index five uninvolved so removal preserves the selected pair at both counts.
    i = 0
    j = int(1 + np.linalg.norm(xy[1 : min(count, 5)] - xy[i], axis=1).argmin())
    near = xy.copy()
    direction = (xy[i] - xy[j]) / np.linalg.norm(xy[i] - xy[j])
    near[i] = xy[j] + direction * (radii[i] + radii[j] + rng.uniform(0.003, 0.012))
    return base, xy[:count], near[:count], radii[:count], j


def layout(seed, cell):
    base, xy, near, radii, j = geometry(seed, cell)
    i = 0
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    frames = []
    refs = []
    gaps = []
    cores = []
    for n in (5, 6):
        far, close = [render(base, p, radii, n, keep) for p in (xy, near)]
        if far[2][0] < 5 or close[2][0] > 3 or close[2][1:] != (i, j):
            raise Reject("gap contrast")
        if not np.array_equal(far[1][1:], close[1][1:]):
            raise Reject("stationary footprints")
        for im, m, g, c in (far, close):
            frames.append(im)
            refs.append(np.pad(m, ((0, 6 - n), (0, 0), (0, 0))))
            gaps.append(g[0])
            cores.append(c)
    empty = render_stocks(base, 0.018, [[]], "cylinder")[0][0].astype(np.int16)
    for im, m in zip(frames, refs, strict=True):
        if not np.array_equal(abs(im.astype(np.int16) - empty).max(-1) > 10, m.any(0)):
            raise Reject("ambiguous removal reference")
    for k in (0, 2):
        away = ~(refs[k][0] | refs[k + 1][0])
        if (
            (abs(frames[k].astype(np.int16) - frames[k + 1]).max(-1) > 10) & away
        ).any():
            raise Reject("unrelated foreground change")
    if any(not np.array_equal(refs[k][:5], refs[k + 2][:5]) for k in (0, 1)):
        raise Reject("extra object perturbed scene")
    return dict(
        frames=np.stack(frames),
        reference=np.stack(refs),
        box=box,
        hopper=hopper,
        ring=ring,
    ), dict(seed=seed, neighbor=j, gaps=gaps, minimum_core=min(cores))


def run(root, base, cell, total):
    folder = root / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    fails = {}
    for offset in range(5000):
        try:
            data, row = layout(base + 10000 * cell + offset, cell)
        except Reject as e:
            key = str(e)
            fails[key] = fails.get(key, 0) + 1
            continue
        np.savez_compressed(folder / f"{row['seed']}.npz", **data)
        rows.append(row)
        if len(rows) == total:
            break
    assert len(rows) == total
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejections=fails)))
    print(cell, len(rows), fails, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("base", "cell", "total"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
