"""Physically re-render a lesson's matched endpoints across piece shape and height."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_static.render import (
    Reject,
    RustBackend,
    downsample,
    episode,
    jepamath_engine,
)
from visible_reservoir.pilot import build

SHAPES = ("cylinder", "square", "elongated")
HEIGHTS = (0.044, 0.018)


def render_condition(base, poses, order, shape, height, vertical):
    sims = []
    for (xy, z, radii), occupied in zip(poses, order, strict=True):
        ep = episode(
            base,
            "visible reservoir",
            [(p, r, "box") for p, r in zip(xy, radii, strict=True)],
        )
        parts = []
        for i, (o, p, h, r) in enumerate(zip(ep.objects, xy, z, radii, strict=True)):
            change = i < len(radii) - int(occupied)
            size = tuple(o.size)
            typ = o.shape
            if change:
                h += (height - HEIGHTS[0]) / 2
                if shape == "cylinder":
                    size = (r, height / 2)
                else:
                    aspect = 3 if shape == "elongated" else 1
                    a = r * np.sqrt(np.pi * aspect) / 2
                    b = a / aspect
                    size = (b, a, height / 2) if vertical[i] else (a, b, height / 2)
                    typ = "box"
                    assert np.isclose(4 * a * b, np.pi * r * r)
            parts.append(
                o.model_copy(
                    update=dict(shape=typ, size=size, start_pos=(*p, float(h)))
                )
            )
        sims.append(RustBackend(ep.model_copy(update=dict(objects=parts)), None))
    rgb, ids = jepamath_engine.render_batch([s.eng for s in sims])
    return downsample(rgb, 128), ids[:, :: ids.shape[1] // 128, :: ids.shape[2] // 128]


def generate(root, cell, count, base_seed):
    dest = root / f"cell-{cell}"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    rejected = Counter()
    for trial in range(6000):
        sid = base_seed + cell * 10000 + trial
        i = len(rows)
        scene = {}
        try:
            original, row = build(
                sid, cell, 6, (i + cell) % 2, (i // 2 + cell) % 2, endpoint_scene=scene
            )
            box = original["box"]
            hopper = original["hopper"]
            keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
            order = row["side_order"]
            vertical = np.random.default_rng([sid, 711]).integers(2, size=6)
            films = []
            for shape in SHAPES:
                heights = []
                for height in HEIGHTS:
                    frames, ids = render_condition(
                        scene["base"], scene["poses"], order, shape, height, vertical
                    )
                    if shape == "cylinder" and height == HEIGHTS[0]:
                        assert np.array_equal(frames, original["frames"])
                    foreground = (
                        abs(frames.astype(np.int16) - original["empty"]).max(-1) > 10
                    ) & keep
                    if not np.array_equal(
                        frames[:, hopper], original["frames"][:, hopper]
                    ):
                        raise Reject("side leakage")
                    for f, ident, occupied in zip(foreground, ids, order, strict=True):
                        n = 6 - int(occupied)
                        index, _ = label(f, np.ones((3, 3)))
                        components = (
                            np.flatnonzero(np.bincount(index.ravel())[1:] >= 3) + 1
                        )
                        if len(components) != n:
                            raise Reject("overlap or missing region")
                        owners = []
                        for idx in range(n):
                            core = (ident == idx + 1) & f
                            if core.sum() < 8:
                                raise Reject("piece visibility")
                            owned, counts = np.unique(index[core], return_counts=True)
                            owners.append(int(owned[counts.argmax()]))
                        if set(owners) != set(components):
                            raise Reject("ambiguous region")
                    heights.append(frames)
                films.append(heights)
        except Reject as e:
            rejected[str(e)] += 1
            continue
        np.savez_compressed(
            dest / f"{sid}.npz",
            frames=np.array(films),
            box=box,
            hopper=hopper,
            ring=original["ring"],
            empty=original["empty"],
        )
        rows.append(row)
        if len(rows) == count:
            break
    assert len(rows) == count and count % 4 == 0, (cell, len(rows), rejected)
    (dest / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=rejected)))
    print(cell, len(rows), rejected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    p.add_argument("count", type=int)
    p.add_argument("base_seed", type=int)
    generate(**vars(p.parse_args()))
