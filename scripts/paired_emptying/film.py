"""Generate a video of successively removing single pieces, viewed only in the main tray."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_static.render import Reject, box_tokens, hopper_px, positions, scene
from resize_lesson.render import sizes
from visible_reservoir.pilot import camera_frames


def initial_geometry(sid, cell, n):
    base = scene(sid, cell)
    center = np.asarray(base.scene.box.center)
    side = np.asarray(base.scene.hopper.center)
    mid = (center + side) / 2
    cam = base.scene.camera.model_copy(
        update=dict(
            pos=(mid[0] + 0.015, mid[1] - 0.12, 0.83), lookat=(*mid, 0.03), fovy=48.0
        )
    )
    base = base.model_copy(
        update=dict(scene=base.scene.model_copy(update=dict(camera=cam)))
    )
    rng = np.random.default_rng([sid, 318276])
    radii = 0.82 * sizes(rng, n)
    xy = center + positions(rng, radii, 0.09, np.asarray(base.scene.box.inner_size) / 2)
    # Take the nearest accessible piece first; the visual comparison only uses initial images.
    order = np.argsort(np.linalg.norm(xy - side, axis=1))[::-1]
    xy, radii = xy[order], radii[order]
    return base, xy, radii, side


def make(sid, cell, n, *, box_aspects=None, farthest_first=False):
    base, xy, radii, side = initial_geometry(sid, cell, n)
    material = float((radii**2).sum())
    if farthest_first:
        xy, radii = xy[::-1], radii[::-1]
        if box_aspects is not None:
            box_aspects = box_aspects[::-1]
    zbox = base.scene.box.wall_thickness + 0.022
    zside = base.scene.hopper.wall_thickness + 0.022
    keep = box_tokens(base).repeat(8, 0).repeat(8, 1) & ~hopper_px(base, 128, 8)[0]
    empty_pose = (np.empty((0, 2)), [], [])
    states = [(xy.copy(), np.full(n, zbox), radii.copy())]
    for k in range(n, 0, -1):
        for t in np.linspace(0, 1, 9)[1:]:
            a = xy[:k].copy()
            h = np.full(k, zbox)
            a[-1] = (1 - t) * a[-1] + t * side
            h[-1] = (1 - t) * zbox + t * zside + 0.09 * np.sin(np.pi * t)
            states.append((a, h, radii[:k]))
        states.append((xy[: k - 1], np.full(k - 1, zbox), radii[: k - 1]))
    rgb, ids = camera_frames(base, [empty_pose, *states], box_aspects=box_aspects)
    empty = rgb[0]
    rgb = rgb[1:]
    ids = ids[1:]
    observed = rgb.copy()
    observed[:, ~keep] = empty[~keep]
    fg = abs(observed.astype(np.int16) - empty).max(-1) > 10
    boundaries = np.arange(n + 1) * 9
    for j, b in enumerate(boundaries):
        cc, _ = label(fg[b], np.ones((3, 3)))
        if (np.bincount(cc.ravel())[1:] >= 3).sum() != n - j:
            raise Reject("unresolved endpoint")
        if any(((ids[b] == i) & keep).sum() < 8 for i in range(1, n - j + 1)):
            raise Reject("small resident")
        if j:
            if not np.array_equal(observed[b - 1], observed[b]):
                raise Reject("disappearance inside crop")
            if not np.array_equal(observed[b][fg[b]], observed[b - 9][fg[b]]):
                raise Reject("resident changes during removal")
            if len({im.tobytes() for im in observed[b - 9 : b]}) < 4:
                raise Reject("motion insufficiently visible")
            for i in range(1, n - j + 1):
                if (((ids[b - 9 : b + 1] == i) & keep).sum((1, 2)) < 8).any():
                    raise Reject("occluded resident")
    if not np.array_equal(observed[-1], empty):
        raise Reject("nonempty terminal frame")
    return dict(
        frames=observed,
        empty=empty,
        box=box_tokens(base),
        hopper=hopper_px(base, 128, 8)[0],
        ring=hopper_px(base, 128, 8)[1],
        endpoints=boundaries,
    ), dict(seed=sid, cell=cell, initial=n, material=material)


def run(root, cell, base_seed, per_size):
    folder = root / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    bad = Counter()
    assert per_size <= 64
    for i in range(4 * per_size):
        for attempt in range(200):
            sid = base_seed + cell * 200000 + 400 * i + 2 * attempt + (i // 4 + i) % 2
            try:
                arrays, row = make(sid, cell, 2 + i % 4)
            except Reject as e:
                bad[str(e)] += 1
                continue
            np.savez_compressed(folder / f"{sid}.npz", **arrays)
            rows.append(row)
            break
        else:
            raise RuntimeError((cell, i, bad))
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(bad))) + "\n"
    )
    print(cell, len(rows), bad, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    p.add_argument("--base-seed", type=int, default=318000000)
    p.add_argument("--per-size", type=int, default=4)
    run(**vars(p.parse_args()))
