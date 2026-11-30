"""Two counterfactual movies with identical, continuously visible object paths."""

import argparse, json
from pathlib import Path
from collections import Counter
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
from scipy.spatial.distance import pdist


def sizes(rng, n):
    # Total projected material sampled independently of the number and of the other endpoint.
    w = rng.uniform(0.48, 1.60, n)
    return np.sqrt(w / w.sum()) * rng.uniform(0.041, 0.060)


def trajectory(rng, n, inner):
    ts = np.linspace(0, 1, 17)
    for _ in range(512):
        r0, r1 = sizes(rng, n), sizes(rng, n)
        angles = (
            np.arange(n) * 2 * np.pi / n
            + rng.uniform(-0.24, 0.24, n)
            + rng.uniform(0, 6)
        )
        radius = rng.uniform(0.055, 0.086, n)
        angle = angles[None] + ts[:, None] * (
            rng.choice([-1, 1]) * rng.uniform(0.85, 1.55) + rng.uniform(-0.25, 0.25, n)
        )
        rr = radius[None] + ts[:, None] * rng.uniform(-0.012, 0.012, n)
        center = rng.uniform(-0.022, 0.022, 2)
        xy = np.stack([rr * np.cos(angle), rr * np.sin(angle)], -1) + center
        size = (1 - ts[:, None]) * r0 + ts[:, None] * r1
        bound = np.maximum(r0, size)
        if np.any(abs(xy) + bound[:, :, None] + 0.003 >= inner):
            continue
        if any(
            (
                pdist(v)
                < np.array(
                    [rr[i] + rr[j] + 0.011 for i in range(n) for j in range(i + 1, n)]
                )
            ).any()
            for v, rr in zip(xy, bound)
        ):
            continue
        return xy, size
    raise Reject("path packing")


def original_paths(rng, n, inner):
    xy, size = trajectory(rng, n, inner)
    return (xy, xy), (np.broadcast_to(size[0], size.shape), size)


def build(seed, cell, save_movies, paths=original_paths, stock_counts=None):
    base = scene(seed, cell)
    tray = base.scene.box
    origin = np.array(tray.center)
    inner = np.array(tray.inner_size) / 2
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper

    def make(xy, rr):
        sim = RustBackend(
            episode(
                base, "resize lesson", [(origin + v, r, "box") for v, r in zip(xy, rr)]
            ),
            None,
        )
        sim.step_to(0.75)
        return sim.eng

    empty = downsample(jepamath_engine.render_batch([make([], [])])[0], 128)[0]
    rng = np.random.default_rng(seed)
    movies = []
    ends = []
    areas = []
    mincore = 999
    meta = []
    rejections = Counter()
    if stock_counts is not None and len(stock_counts) != 8:
        raise ValueError("each layout must contain eight stocks")
    for stock in range(8):
        n = 3 + stock // 4
        if stock_counts is not None:
            n = stock_counts[stock]
            rng = np.random.default_rng(np.random.SeedSequence([seed, stock, 224]))
        for attempt in range(32):
            paths_xy, sizes_by_arm = paths(rng, n, inner)
            frames = []
            counts = []
            valid = True
            for scale in range(2):
                engines = [
                    make(v, s)
                    for v, s in zip(paths_xy[scale], sizes_by_arm[scale], strict=True)
                ]
                rgb, seg = jepamath_engine.render_batch(engines)
                rgb = downsample(rgb, 128)
                area = []
                for j, im in enumerate(rgb):
                    mask = (abs(im.astype(np.int16) - empty).max(-1) > 10) & keep
                    regions, k = label(mask, np.ones((3, 3)))
                    regionsizes = np.bincount(regions.ravel())[1:]
                    ids = seg[j, :: seg.shape[1] // 128, :: seg.shape[2] // 128]
                    core = min(int(np.sum((ids == i) & keep)) for i in range(1, n + 1))
                    if (regionsizes >= 3).sum() != n or core < 8:
                        valid = False
                        break
                    mincore = min(mincore, core)
                    area.append(int(mask.sum()))
                if not valid:
                    break
                frames.append(rgb)
                counts.append(area)
            if valid:
                break
            rejections[f"readability true {n}"] += 1
        else:
            raise Reject("visibility")
        assert np.array_equal(frames[0][0], frames[1][0])
        ends.append([frames[0][0], frames[0][-1], frames[1][-1]])
        if save_movies:
            movies.append(frames)
        areas.append(counts)
        meta.append(
            dict(
                r0=sizes_by_arm[1][0].tolist(),
                r1=sizes_by_arm[1][-1].tolist(),
                xy=paths_xy[1].tolist(),
            )
        )
    data = dict(frames=np.array(ends), empty=empty, box=box, hopper=hopper, ring=ring)
    return (
        data,
        dict(
            seed=seed, core=mincore, areas=areas, meta=meta, rejections=dict(rejections)
        ),
        movies,
    )


def run(out, base, cell, num, paths=original_paths):
    dst = out / f"cell-{cell}"
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    reject = Counter()
    for i in range(num * 8):
        seed = base + cell * 10000 + i
        try:
            data, meta, movies = build(seed, cell, cell == 0 and not rows, paths)
        except Reject as exc:
            reject[str(exc)] += 1
            continue
        if movies:
            np.savez_compressed(out / "example.npz", movies=movies)
        np.savez_compressed(dst / f"{seed}.npz", **data)
        rows.append(meta)
        print(seed, len(rows), flush=True)
        if len(rows) == num:
            break
    assert len(rows) == num
    (dst / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=reject)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("base", type=int)
    p.add_argument("cell", type=int)
    p.add_argument("num", type=int)
    a = p.parse_args()
    run(a.dest, a.base, a.cell, a.num)
