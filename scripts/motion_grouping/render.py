"""One object moves at a time. Derive its initial footprint from three RGB observations."""

import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.ndimage import label, distance_transform_edt
from inventory_material.exact import render_stocks, scene
from inventory_static.render import Reject, positions, box_tokens, hopper_px


from motion_grouping.footprints import difference, motion_target


def path(rng, xy, dims, j, inner):
    rim = inner - dims[j] - 0.012
    others = np.arange(len(xy)) != j
    clearance = dims[others] + dims[j] + 0.009
    lo = xy[others] - clearance
    hi = xy[others] + clearance
    points = [xy[j]]
    for leg in range(2):
        start = points[-1]
        candidates = rng.uniform(-rim, rim, (320, 2))
        separated = np.ones(len(candidates), dtype=bool)
        for old in points:
            separated &= (np.abs(candidates - old) > 2 * dims[j] + 0.012).any(-1)
        # Continuous swept box against each neighboring rectangle, including between sampled frames.
        delta = candidates - start
        delta = np.where(delta == 0, 1e-15, delta)
        t0 = (lo[None] - start) / delta[:, None, :]
        t1 = (hi[None] - start) / delta[:, None, :]
        enter = np.maximum(np.minimum(t0, t1).max(-1), 0.0)
        leave = np.minimum(np.maximum(t0, t1).min(-1), 1.0)
        options = np.flatnonzero(separated & ~(enter <= leave).any(-1))
        if not len(options):
            raise Reject("motion path")
        points.append(candidates[rng.choice(options)])
    return np.concatenate(
        [np.linspace(points[0], points[1], 5), np.linspace(points[1], points[2], 5)[1:]]
    )


def layout(seed, cell, n, shape="box"):
    rng = np.random.default_rng(seed)
    base = scene(seed, cell)
    inner = np.asarray(base.scene.box.inner_size) / 2
    area_radius = rng.uniform(0.012, 0.026, n)
    ratio = np.exp(rng.uniform(-1.45, 1.45, n))
    dims = np.c_[area_radius * np.sqrt(ratio), area_radius / np.sqrt(ratio)]
    if shape == "cylinder":
        dims = np.repeat((2 * area_radius / np.sqrt(np.pi))[:, None], 2, axis=1)
    radii = np.linalg.norm(dims, axis=1)
    xy = positions(rng, radii, 0.105, inner)
    paths = [path(rng, xy, dims, j, inner) for j in range(n)]
    return render_paths(base, seed, xy, dims, paths, shape)


def render_paths(base, seed, xy, dims, paths, shape="box", *, focal_color=None):
    n = len(dims)
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    fixed = list(zip(xy, dims))
    base_rows = [[], fixed] + [
        [e for k, e in enumerate(fixed) if k != j] for j in range(n)
    ]
    if focal_color is None:
        baseline, seg = render_stocks(base, 0.018, base_rows, shape)
    else:
        # Empty and focal-removal scenes have no focal object to recolor.
        outer, ids_outer = render_stocks(
            base, 0.018, [base_rows[0], base_rows[-1]], shape
        )
        middle, ids_middle = render_stocks(
            base, 0.018, base_rows[1:-1], shape, focal_color=focal_color
        )
        baseline = np.concatenate((outer[:1], middle, outer[1:]))
        seg = np.concatenate((ids_outer[:1], ids_middle, ids_outer[1:]))
    empty, start = baseline[:2]
    truth = np.stack([difference(start, v) for v in baseline[2:]])
    if np.any(truth & ~keep) or np.any(truth.sum(0) > 1):
        raise Reject("outside tray or overlap")
    clips = []
    stats = []
    for j, poses in enumerate(paths):
        rows = []
        for p in poses[1:]:
            pieces = list(fixed)
            pieces[j] = (p, dims[j])
            rows.append(pieces)
        frames, ids = render_stocks(base, 0.018, rows, shape, focal_color=focal_color)
        clip = np.concatenate((start[None], frames))
        core_min = 10000
        for frame, sg in zip(clip, np.concatenate([seg[1:2], ids])):
            m = difference(frame, empty) & keep
            if label(m, np.ones((3, 3)))[1] != n:
                raise Reject("unresolved objects")
            sample = sg[:: sg.shape[0] // 128, :: sg.shape[1] // 128]
            core_min = min(
                core_min,
                min(int(((sample == k) & keep).sum()) for k in range(1, n + 1)),
            )
        if core_min < 8:
            raise Reject("small core")
        motion = motion_target(clip)
        ref = truth[j]
        overlap = (motion & ref).sum() / (motion | ref).sum()
        if overlap < 0.95 or (motion & truth[np.arange(n) != j].any(0)).any():
            raise Reject("motion target ambiguity")
        dist = distance_transform_edt(~truth[np.arange(n) != j].any(0))
        stats.append(
            dict(
                iou=float(overlap),
                area=int(ref.sum()),
                min_core=int(core_min),
                nearest_px=float(dist[ref].min()),
            )
        )
        clips.append(clip)
    return dict(
        clips=np.stack(clips),
        box=box,
        ring=ring,
        hopper=hopper,
        empty=empty,
        reference=truth,
    ), dict(seed=seed, objects=n, measures=stats)


def run(dest, base, cell, total, shape="box"):
    folder = dest / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(base + cell)
    ns = np.resize(np.arange(2, 6), total)
    rng.shuffle(ns)
    accepted = []
    fails = Counter()
    for j in range(total * 25):
        try:
            arrays, row = layout(
                base + cell * 10000 + j, cell, int(ns[len(accepted)]), shape
            )
        except Reject as exc:
            fails[str(exc)] += 1
            continue
        np.savez_compressed(folder / f"{row['seed']}.npz", **arrays)
        accepted.append(row)
        if len(accepted) == total:
            break
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=accepted, rejected=fails))
    )
    print(cell, len(accepted), dict(fails), flush=True)
    if len(accepted) != total:
        raise RuntimeError("Unfilled motion grouping cell")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    for k in ("base", "cell", "total"):
        p.add_argument(k, type=int)
    p.add_argument("--shape", choices=["box", "cylinder"], default="box")
    run(**vars(p.parse_args()))
