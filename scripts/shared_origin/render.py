"""Four independent rearrangements of each initial tray, with two later views per branch."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_static.render import (
    scene,
    box_tokens,
    hopper_px,
    episode,
    RustBackend,
    jepamath_engine,
    downsample,
    Reject,
)
from resize_lesson.render import sizes


def pose(rng, n):
    return (
        rng.uniform(-np.pi, np.pi),
        rng.uniform(-0.13, 0.13, n),
        rng.uniform(0.061, 0.078, n),
        rng.uniform(-0.018, 0.018, 2),
        sizes(rng, n),
    )


def segment(a, b, n):
    # Preserve angular order during the move. The phase, sizes and center of each target are sampled independently.
    t = np.linspace(0, 1, 17)[:, None]
    phase = (b[0] - a[0] + np.pi) % (2 * np.pi) - np.pi
    angle = 2 * np.pi * np.arange(n) / n + a[0] + t * phase + (1 - t) * a[1] + t * b[1]
    radius = (1 - t) * a[2] + t * b[2]
    center = (1 - t) * a[3] + t * b[3]
    xy = (
        np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1)
        + center[:, None, :]
    )
    return xy, (1 - t) * a[4] + t * b[4]


def build(seed, cell, offset, sample, origins_per_quantity=1):
    base = scene(seed, cell)
    origin = np.array(base.scene.box.center)
    half = np.array(base.scene.box.inner_size) / 2
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper

    def eng(xy, rr):
        sim = RustBackend(
            episode(
                base,
                "shared visible origin",
                [(origin + p, r, "box") for p, r in zip(xy, rr)],
            ),
            None,
        )
        sim.step_to(0.75)
        return sim.eng

    empty = downsample(jepamath_engine.render_batch([eng([], [])])[0], 128)[0]
    frames = []
    records = []
    example = None
    for group in range(2 * origins_per_quantity):
        n = 3 + offset + group // origins_per_quantity
        root_rng = np.random.default_rng([seed, group, 238])
        src = pose(root_rng, n)
        first = None
        for branch in range(4):
            rng = np.random.default_rng([seed, group, branch, 239])
            for attempt in range(96):
                mid, end = pose(rng, n), pose(rng, n)
                a, ar = segment(src, mid, n)
                b, br = segment(mid, end, n)
                xy = np.concatenate([a, b[1:]])
                rr = np.concatenate([ar, br[1:]])
                pairs = np.triu_indices(n, 1)
                dist = np.linalg.norm(xy[:, pairs[0]] - xy[:, pairs[1]], axis=-1)
                if (np.abs(xy) + rr[..., None] + 0.003 >= half).any() or (
                    dist < rr[:, pairs[0]] + rr[:, pairs[1]] + 0.011
                ).any():
                    continue
                rgb, seg = jepamath_engine.render_batch(
                    [eng(p, r) for p, r in zip(xy, rr)]
                )
                rgb = downsample(rgb, 128)
                stride = seg.shape[1] // 128
                core = 10000
                for im, ids in zip(rgb, seg[:, ::stride, ::stride]):
                    fg = (abs(im.astype(np.int16) - empty).max(-1) > 10) & keep
                    cc, _ = label(fg, np.ones((3, 3)))
                    areas = np.bincount(cc.ravel())[1:]
                    visible = np.bincount(ids[keep].astype(int), minlength=n + 1)[
                        1 : n + 1
                    ]
                    if visible.min() < 8 or (areas >= 3).sum() != n:
                        break
                    core = min(core, int(visible.min()))
                else:
                    break
            else:
                raise Reject("no separated branch")
            if first is None:
                first = rgb[0]
            assert np.array_equal(first, rgb[0])
            frames.append(rgb[[0, 16, 32]])
            records.append(dict(count=n, core=core, tries=attempt + 1))
            if sample and group == 0 and branch == 0:
                example = rgb
    frames = np.array(frames)
    assert (
        len({im.tobytes() for im in frames[:, 0]}) == 2 * origins_per_quantity
        and len({v.tobytes() for v in frames[:, 1:].reshape(-1, 128, 128, 3)})
        == 16 * origins_per_quantity
    )
    return (
        dict(frames=frames, empty=empty, box=box, hopper=hopper, ring=ring),
        records,
        example,
    )


def run(root, base, cell, count, origins_per_quantity=1):
    folder = root / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    miss = Counter()
    for step in range(12 * count):
        seed = base + cell * 10000 + step
        offset = (0, -1, 1, 0)[(len(rows) + cell) % 4]
        try:
            data, records, movie = build(
                seed, cell, offset, cell == 0 and not rows, origins_per_quantity
            )
        except Reject as e:
            miss[str(e)] += 1
            continue
        np.savez_compressed(folder / f"{seed}.npz", **data)
        if movie is not None:
            np.savez_compressed(root / "example.npz", frames=movie)
        rows.append(dict(seed=seed, offset=offset, stocks=records))
        print(seed, len(rows), flush=True)
        if len(rows) == count:
            break
    assert len(rows) == count
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=miss)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("base", "cell", "count"):
        p.add_argument(k, type=int)
    p.add_argument("--origins-per-quantity", type=int, choices=(1, 2), default=1)
    run(**vars(p.parse_args()))
