"""Render a single rigid block and two touching blocks with exactly identical endpoint RGB."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_material.exact import render_stocks, scene
from inventory_static.render import Reject, box_tokens, hopper_px


def layout(seed, cell):
    rng = np.random.default_rng(seed)
    base = scene(seed, cell)
    inner = np.array(base.scene.box.inner_size) / 2
    center = rng.uniform(-0.025, 0.025, 2)
    axis = int(rng.integers(2))
    a, b = rng.uniform(0.013, 0.024, 2)
    h = rng.uniform(0.014, 0.025)
    along = np.eye(2)[axis]
    perp = np.eye(2)[1 - axis]
    full = (a + b) * along + h * perp
    dims = np.array([a * along + h * perp, b * along + h * perp])
    xy = np.array([center - b * along, center + a * along])
    empty, one, two = render_stocks(
        base, 0.018, [[], [(center, full)], list(zip(xy, dims))], posed=True
    )[0]
    if not np.array_equal(one, two):
        raise Reject("endpoint rgb difference")
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    delta = rng.uniform(0.021, 0.042)
    drift = rng.uniform(-0.012, 0.012) * perp
    # Match the area-weighted mean squared displacement at the midpoint; preserve total material.
    apart = (
        np.array([-delta * b / (a + b) * 2 * along, delta * a / (a + b) * 2 * along])
        + drift
    )
    energy = np.average(np.square(apart).sum(1), weights=[a, b])
    theta = rng.uniform(0, 2 * np.pi)
    whole = np.sqrt(energy) * np.array([np.cos(theta), np.sin(theta)])
    if (abs(xy + apart) + dims + 0.005 >= inner).any() or (
        abs(center + whole) + full + 0.005 >= inner
    ).any():
        raise Reject("edge")
    levels = (0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0)
    sets = [[(center + t * whole, full)] for t in levels] + [
        list(zip(xy + t * apart, dims)) for t in levels
    ]
    images, seg = render_stocks(base, 0.018, sets, posed=True)
    frames = images.reshape(2, 9, 128, 128, 3)
    assert np.array_equal(frames[0, 0], one) and np.array_equal(frames[1, 0], one)
    assert np.array_equal(frames, frames[:, ::-1])
    masks = abs(frames.astype(np.int16) - empty).max(-1) > 10
    if (masks & ~keep).any():
        raise Reject("outside view")
    totals = [[label(m, np.ones((3, 3)))[1] for m in clip] for clip in masks]
    if totals[0] != [1] * 9 or totals[1][0] != 1 or totals[1][4] != 2:
        raise Reject("unresolved reveal")
    stride = seg.shape[1] // 128
    sample = seg[:, ::stride, ::stride]
    core = min(
        ((sample[9 + j] == object_id) & keep).sum()
        for j in range(9)
        for object_id in (1, 2)
    )
    if core < 8:
        raise Reject("small core")
    meta = dict(
        seed=seed,
        axis=axis,
        volume_ratio=float(np.prod(dims, axis=1).sum() / np.prod(full)),
        minimum_core=int(core),
        physical_rms_motion=float(np.sqrt(energy)),
        center_xy=center.tolist(),
        full_half_extents=full.tolist(),
        component_counts=totals,
    )
    return dict(frames=frames, empty=empty, box=box, ring=ring, hopper=hopper), meta


def run(folder, base, cell, n):
    folder = folder / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    rejected = Counter()
    for i in range(n * 100):
        try:
            data, row = layout(base + 10000 * cell + i, cell)
        except Reject as e:
            rejected[str(e)] += 1
            continue
        np.savez_compressed(folder / f"{row['seed']}.npz", **data)
        rows.append(row)
        if len(rows) == n:
            break
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=rejected))
    )
    print(cell, len(rows), dict(rejected), flush=True)
    assert len(rows) == n


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    for k in ("base", "cell", "n"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
