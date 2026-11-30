"""Render visible approaches with paired ending, path and removal-mask checks."""

from pathlib import Path
from collections import Counter
import argparse, json
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from appearance.frames import visibility, view
from inventory_static.render import Reject, box_tokens, hopper_px
from inventory_material.exact import render_stocks
from cylinder_spacing.render import geometry
from palette_transfer.render import settings, OBJECTS, TRAYS
from material_lesson.render import FRESH_OBJECTS, FRESH_TRAYS
from motion_grouping.render import difference, motion_target


def layout(
    seed, cell, *, move_neighbor=False, step_fraction=1.0, alternate_palette=False
):
    rng = np.random.default_rng(seed)
    base, _, end, r, neighbor = geometry(seed, cell)
    n = 5 + (seed // 4) % 2
    end = end[:n]
    r = r[:n]
    if move_neighbor:
        # Internally place the approaching cylinder first, keeping the same final geometry.
        order = np.arange(n)
        order[0], order[neighbor] = neighbor, 0
        end, r = end[order], r[order]
    colors = (OBJECTS, TRAYS) if alternate_palette else (FRESH_OBJECTS, FRESH_TRAYS)
    base = settings(base, seed, *colors)[3]
    rim = np.asarray(base.scene.box.inner_size) / 2 - r[0] - 0.009
    fixed = end[1:]
    separation = r[0] + r[1:] + 0.001
    poses = [end[0]]
    for leg in range(2):
        candidates = rng.uniform(-rim, rim, (512, 2))
        options = []
        for pt in candidates:
            if any(np.linalg.norm(pt - v) < 2 * r[0] + 0.015 for v in poses):
                continue
            if (np.linalg.norm(fixed - pt, axis=1) < separation + 0.025).any():
                continue
            d = pt - poses[-1]
            t = np.clip((fixed - poses[-1]) @ d / (d @ d), 0, 1)
            if (
                np.linalg.norm(poses[-1] + t[:, None] * d - fixed, axis=1) < separation
            ).any():
                continue
            options.append(pt)
        if not options:
            raise Reject("no clear approach")
        poses.append(options[rng.integers(len(options))])
    route = np.concatenate(
        (np.linspace(poses[2], poses[1], 5), np.linspace(poses[1], poses[0], 5)[1:])
    )
    assert 0 < step_fraction <= 1
    if step_fraction < 1:
        route[-4:-1] = route[-1] + step_fraction * (route[-4:-1] - route[-1])
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    parts = [(p, np.repeat(rad, 2)) for p, rad in zip(end, r, strict=True)]
    states = [[(p, parts[0][1]), *parts[1:]] for p in route]
    empty = render_stocks(base, 0.018, [[]], "cylinder")[0][0]
    frames = render_stocks(base, 0.018, states, "cylinder")[0]
    controls = render_stocks(
        base, 0.018, [parts[:j] + parts[j + 1 :] for j in range(n)], "cylinder"
    )[0]
    refs = difference(frames[-1], controls)
    stationary = controls[0]
    stationary_masks = refs[1:]
    moving_centers = []
    gray_separate = True
    for im in frames:
        fg = difference(im, empty)
        if label(fg, np.ones((3, 3)))[1] != n or (fg & ~keep).any():
            raise Reject("unresolved intermediate RGB")
        moving = difference(im, stationary)
        if (
            not np.array_equal(fg, moving | stationary_masks.any(0))
            or (moving & stationary_masks.any(0)).any()
        ):
            raise Reject("perturbed stationary foreground")
        moving_centers.append(np.argwhere(moving).mean(0))
        gray = visibility(
            im, empty, np.concatenate((moving[None], stationary_masks)), keep
        )
        if gray != (n, n, True):
            gray_separate = False
    if not gray_separate:
        raise Reject("unresolved intermediate gray")
    if (
        not np.array_equal(refs.any(0), difference(frames[-1], empty))
        or refs.sum(0).max() != 1
    ):
        raise Reject("removal masks")
    if visibility(frames[-1], empty, refs, keep) != (n, n, True):
        raise Reject("unresolved terminal gray")
    pt = [np.argwhere(m) for m in refs]
    gaps = [
        (float(cKDTree(pt[i]).query(pt[j])[0].min()), i, j)
        for i in range(n)
        for j in range(i + 1, n)
    ]
    gap, i, j = min(gaps)
    if (i, j) != (0, neighbor) or gap > 3:
        raise Reject("terminal gap")

    def overlap(a, b):
        return (a & b).sum() / (a | b).sum()

    motion = [
        motion_target(view(frames, cam)[::-1]) & keep for cam in ("color", "gray")
    ]
    assert not motion_target(np.repeat(frames[-1:], 9, 0)).any()
    return dict(frames=frames, reference=refs, box=box, ring=ring, hopper=hopper), dict(
        seed=seed,
        n=n,
        neighbor=neighbor,
        gap=gap,
        last_four_span=float(np.linalg.norm(moving_centers[-4] - moving_centers[-1])),
        minimum_swept_clearance=float(
            min(
                np.min(
                    np.linalg.norm(
                        a
                        + np.clip((fixed - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)[
                            :, None
                        ]
                        * (b - a)
                        - fixed,
                        axis=1,
                    )
                    - r[1:]
                    - r[0]
                )
                for a, b in zip(route[:-1], route[1:])
            )
        ),
        motion_iou=[overlap(m, refs[0]) for m in motion],
        stationary_contamination=[int((m & refs[1:].any(0)).sum()) for m in motion],
    )


def render(root, base, cell, per_stratum):
    root = root / f"cell-{cell}"
    root.mkdir(exist_ok=True, parents=True)
    rows = []
    bad = Counter()
    counts = Counter()
    for i in range(9900):
        seed = base + cell * 10000 + i
        n = 5 + (seed // 4) % 2
        key = (n, seed % 4)
        if counts[key] >= per_stratum:
            continue
        try:
            data, row = layout(seed, cell)
        except Reject as e:
            bad[str(e)] += 1
            continue
        assert row["minimum_swept_clearance"] >= 0.001 - 1e-10
        np.savez_compressed(root / f"{seed}.npz", **data)
        rows.append(row)
        counts[key] += 1
        if len(rows) == 8 * per_stratum:
            break
    assert len(rows) == 8 * per_stratum
    (root / "manifest.json").write_text(json.dumps(dict(rows=rows, rejections=bad)))
    print(cell, len(rows), bad, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("base", "cell", "per_stratum"):
        p.add_argument(k, type=int)
    render(**vars(p.parse_args()))
