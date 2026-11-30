"""Generate matched motion clips differing only in the focal piece's albedo."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from appearance.frames import luma
from inventory_static.render import Reject
from motion_grouping.render import path, render_paths
from motion_grouping.footprints import difference, motion_target
from pixel_detail.focal_paint import PAINTS
from small_piece.thin_start import start


def make(sid, cell, n, near):
    physical, _, _ = start(sid, cell, n, near)
    base, xy, big, thin = physical
    rng = np.random.default_rng([sid, 295789])
    routes = [
        path(rng, xy, big, j, np.asarray(base.scene.box.inner_size) / 2)
        for j in range(n)
    ]
    variants = [
        render_paths(base, sid, xy, thin, routes, focal_color=p) for p in PAINTS
    ]
    a, b = [v[0] for v in variants]
    assert np.array_equal(a["empty"], b["empty"]) and np.array_equal(
        a["reference"][:-1], b["reference"][:-1]
    )
    union = a["reference"][-1] | b["reference"][-1]
    # On non-focal motion clips the focal piece stays put. During its own
    # motion use foreground difference from the fixed empty scene and subtract
    # the other stationary pieces; erosion is unnecessary for isolated objects.
    for j in range(n):
        for t, (left, right) in enumerate(
            zip(a["clips"][j], b["clips"][j], strict=True)
        ):
            support = (
                union
                if j < n - 1
                else (
                    (difference(left, a["empty"]) | difference(right, b["empty"]))
                    & ~a["reference"][:-1].any(0)
                )
            )
            assert not (
                (left != right).any(-1)
                & ~binary_dilation(support, structure=np.ones((3, 3)))
            ).any()
    levels = [
        float(
            abs(luma(d["clips"][0, 0]).astype(float) - luma(d["empty"]))[union].mean()
        )
        for d in (a, b)
    ]
    if levels[0] == levels[1]:
        raise Reject("equal contrast")
    order = np.argsort(levels)
    arrays = {}
    stats = []
    for label, i in zip(("low", "high"), order, strict=True):
        data, info = variants[i]
        assert all(
            np.array_equal(clip[0], data["clips"][0, 0]) for clip in data["clips"]
        )
        areas = [int(motion_target(clip).sum()) for clip in data["clips"]]
        arrays[label] = data["clips"]
        stats.append(
            dict(
                paint=int(i),
                level=levels[i],
                focal_area=areas[-1],
                min_iou=min(m["iou"] for m in info["measures"]),
            )
        )
    return dict(
        **arrays, **{k: a[k] for k in ("box", "hopper", "ring", "empty")}
    ), dict(seed=sid, cell=cell, quantity=n, near=near, low=stats[0], high=stats[1])


def run(root, cell, count, base_seed):
    assert count % 8 == 0
    dest = root / f"cell-{cell}"
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    rejected = Counter()
    for idx in range(count):
        n = 2 + (idx // 2) % 4
        near = bool(idx % 2)
        for attempt in range(4800 if base_seed == 296000000 else 1200):
            bank, offset = divmod(attempt, 1200)
            stream = base_seed if bank == 0 else 298000000 + (bank - 1) * 1000000
            sid = stream + cell * 150000 + idx * 1200 + offset
            try:
                arrays, row = make(sid, cell, n, near)
            except Reject as e:
                rejected[str(e)] += 1
                continue
            np.savez_compressed(dest / f"{sid}.npz", **arrays)
            rows.append(row)
            break
        else:
            raise RuntimeError((cell, n, near, rejected))
    (dest / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=rejected)))
    print(
        cell,
        len(rows),
        np.mean([r["high"]["level"] - r["low"]["level"] for r in rows]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("cell", "count", "base_seed"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
