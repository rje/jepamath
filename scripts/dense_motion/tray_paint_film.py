"""Match two-tray motion paths across original and physically varied tray paints."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from dense_motion.paint_film import reflectance
from dense_motion.two_trays import capture, setup
from inventory_material.exact import (
    stock_scene,
    render_stocks,
    downsample,
    jepamath_engine,
)
from inventory_static.render import Reject
from motion_grouping.render import path
from motion_grouping.footprints import motion_target, difference


def film(base, parts, regions, paths, shape):
    start, verified = capture(base, parts, regions, shape)
    real_empty = render_stocks(base, 0.018, [[]], shape)[0][0]
    if (verified.sum((1, 2)) < 12).any() or (verified.sum(0) > 1).any():
        raise Reject("unresolved physical stock")
    clips = []
    targets = []
    blank = start.copy()
    for j, route in enumerate(paths):
        sims = []
        for xy in route[1:]:
            pieces = parts.copy()
            pieces[j] = (xy, parts[j][1])
            sim = stock_scene(base, 0.018, pieces, shape, regions=regions)
            sim.step_to(0.75)
            sims.append(sim)
        frames = downsample(jepamath_engine.render_batch([s.eng for s in sims])[0], 128)
        clip = np.concatenate([start[None], frames])
        m = motion_target(clip)
        if (m & verified[j]).sum() / max(1, (m | verified[j]).sum()) < 0.98:
            raise Reject("unclean observed motion")
        # Immediate surroundings also include anti-aliasing pixels below the mask threshold.
        neighborhood = binary_dilation(m, iterations=2)
        blank[neighborhood] = clip[4][neighborhood]
        clips.append(clip)
        targets.append(m)
    t = np.stack(targets)
    if (t.sum(0) > 1).any() or not np.array_equal(
        t.any(0), difference(start, real_empty)
    ):
        raise Reject("incomplete motion coverage")
    if abs(blank.astype(np.int16) - real_empty).max() > 5:
        raise Reject("visible blank residue")
    return np.stack(clips), blank


def make(sid, c, rank):
    n = 2 + rank % 4
    shape = ("box", "cylinder")[(rank // 4 + c) % 2]
    rng = np.random.default_rng([380119, sid])
    b, parts = setup(sid, c, n, shape)
    palette = (rank // 8 + c) % 3
    obj = ((0.95, 0.54, 0.12, 1.0), (0.26, 0.90, 0.55, 1.0), reflectance(rng))[palette]
    b = b.model_copy(
        update={"objects": [o.model_copy(update={"color": obj}) for o in b.objects]}
    )
    regions = ["box" if j % 2 == 0 else "hopper" for j in range(n)]
    xy = np.stack([v[0] for v in parts])
    dims = np.stack([v[1] for v in parts])
    paths = []
    for j, name in enumerate(regions):
        indices = np.flatnonzero(np.array(regions) == name)
        inner = np.array(getattr(b.scene, name).inner_size) / 2
        paths.append(
            path(
                rng,
                xy[indices],
                dims[indices],
                int(np.where(indices == j)[0][0]),
                inner,
            )
        )
    colors = [reflectance(rng) for _ in range(2)]
    if np.linalg.norm(np.subtract(colors[0][:3], colors[1][:3])) < 0.18:
        raise Reject("similar tray paints")
    trays = {
        name: getattr(b.scene, name).model_copy(update={"color": color})
        for name, color in zip(("box", "hopper"), colors, strict=True)
    }
    new = b.model_copy(update={"scene": b.scene.model_copy(update=trays)})
    data = {}
    for arm, base in (("original", b), ("repaint", new)):
        data[arm], data[arm + "_blank"] = film(base, parts, regions, paths, shape)
    assert np.any(data["original_blank"] != data["repaint_blank"])
    return data, dict(seed=sid, n=n, shape=shape, palette=palette, tray_colors=colors)


def render(root, c):
    dest = root / "fit" / f"cell-{c}"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    rejected = Counter()
    for rank in range(64):
        for attempt in range(500):
            sid = 380_000_000 + c * 200_000 + rank * 1000 + attempt
            try:
                data, row = make(sid, c, rank)
            except Reject as exc:
                rejected[str(exc)] += 1
                continue
            np.savez_compressed(dest / f"{sid}.npz", **data)
            rows.append(row)
            break
        else:
            raise RuntimeError((c, rank, rejected))
    (dest / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(rejected))) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int, required=True)
    a = p.parse_args()
    render(a.root, a.cell)
