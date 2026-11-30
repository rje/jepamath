"""Match one versus two middle pieces, then render each pair with shared extreme pieces."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_static.render import (
    scene,
    positions,
    Reject,
    episode,
    RustBackend,
    downsample,
    jepamath_engine,
    hopper_px,
    box_tokens,
)


def stock_scene(
    base, height, parts, shape="box", *, posed=False, focal_color=None, regions=None
):
    if regions is None:
        regions = ["box"] * len(parts)
    trays = [getattr(base.scene, name) for name in regions]
    items = [
        (np.asarray(tray.center) + xy, np.sqrt(4 * a * b / np.pi), name)
        for (xy, (a, b)), tray, name in zip(parts, trays, regions, strict=True)
    ]
    ep = episode(base, "static", items)
    objects = [
        o.model_copy(
            update=dict(
                shape=shape,
                size=(a, b, height / 2) if shape == "box" else (a, height / 2),
                mass=1200 * (4 * a * b if shape == "box" else np.pi * a * a) * height,
                start_pos=(
                    *o.start_pos[:2],
                    tray.wall_thickness + height / 2 + (0.0 if posed else 0.004),
                ),
            )
        )
        for o, (_, (a, b)), tray in zip(ep.objects, parts, trays, strict=True)
    ]
    if focal_color is not None:
        objects[-1] = objects[-1].model_copy(update=dict(color=focal_color))
    return RustBackend(ep.model_copy(update=dict(objects=objects)), None)


def render_stocks(
    base, height, sets, shape="box", *, posed=False, focal_color=None, resolution=128
):
    sims = [
        stock_scene(base, height, s, shape, posed=posed, focal_color=focal_color)
        for s in sets
    ]
    if not posed:
        for s in sims:
            s.step_to(0.75)
    rgb, seg = jepamath_engine.render_batch([s.eng for s in sims])
    return downsample(rgb, resolution), seg


def layout(seed, cell, family="ordinary", match_aspect=False):
    rng = np.random.default_rng(seed)
    base = scene(seed, cell)
    tray = base.scene.box
    inner = np.asarray(tray.inner_size) / 2
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    height = 0.018
    total = np.pi * rng.uniform(0.045, 0.054) ** 2
    big = rng.uniform(
        *{
            "ordinary": (0.50, 0.61),
            "dominant": (0.68, 0.75),
            "dispersed": (0.48, 0.51),
        }[family]
    )
    small = rng.uniform(0.055, 0.080)
    middle = 1 - big - small

    def render(sets):
        return render_stocks(base, height, sets)

    def shape(share, aspect):
        return (
            np.sqrt(share * total)
            * np.array([np.sqrt(aspect), 1 / np.sqrt(aspect)])
            / 2
        )

    empty = render([[]])[0][0]

    def signature(image, seg, n):
        mask = (np.abs(image.astype(np.int16) - empty).max(-1) > 10) & keep
        cc, k = label(mask, np.ones((3, 3)))
        ids = seg[:: seg.shape[0] // 128, :: seg.shape[1] // 128]
        core = min(int(((ids == j) & keep).sum()) for j in range(1, n + 1))
        if k != n or core < 8:
            return None
        areas = np.sort(np.bincount(cc.ravel())[1:])
        padded = np.pad(mask, 1)
        extremes = (int(areas[0]), int(areas[-1]))
        if match_aspect and n >= 3:
            extents = [
                np.ptp(np.asarray(np.nonzero(cc == k)), axis=1) + 1
                for k in range(1, n + 1)
            ]
            extremes += (max(side.max() / side.min() for side in extents),)
        return (
            (int(areas.sum()), int(sum(np.diff(padded, axis=j).sum() for j in (0, 1)))),
            extremes,
            core,
        )

    pools = [defaultdict(list), defaultdict(list)]
    used = set()
    rows = []
    frames = []
    keys = []
    for batch in range(64):
        samples = []
        for i in range(32):
            n = i % 2 + 1
            prop = rng.uniform(0.38, 0.62)
            shares = middle * (
                np.array([1.0]) if n == 1 else np.array([prop, 1 - prop])
            )
            dims = np.array([shape(s, np.exp(rng.uniform(-2.1, 2.1))) for s in shares])
            xy = positions(rng, np.linalg.norm(dims, axis=1), 0.095, inner)
            samples.append(list(zip(xy, dims)))
        rgb, seg = render(samples)
        for i, s in enumerate(samples):
            sig = signature(rgb[i], seg[i], len(s))
            if sig:
                pools[i % 2][sig[0]].append(s)
        for key in sorted(pools[0].keys() & pools[1].keys() - used):
            if len(rows) == 5:
                break
            one, two = [v[key][rng.integers(len(v[key]))] for v in pools]
            # New positions, proportions and orientations for the shared extreme objects in each pair.
            dims = [shape(s, np.exp(rng.uniform(-1.4, 1.4))) for s in (big, small)]
            if match_aspect:
                dims[1] = shape(
                    small, np.exp(rng.choice([-1, 1]) * rng.uniform(2.6, 3.2))
                )
            mids = one + two
            for _ in range(50):
                xy = positions(rng, np.linalg.norm(dims, axis=1), 0.105, inner)
                if all(
                    np.linalg.norm(a - p)
                    > np.linalg.norm(d) + np.linalg.norm(v) + 0.009
                    for a, d in zip(xy, dims)
                    for p, v in mids
                ):
                    break
            else:
                continue
            anchors = list(zip(xy, dims))
            sets = [anchors + one, anchors + two]
            pair, segs = render(sets)
            stats = [
                signature(im, sg, len(parts)) for im, sg, parts in zip(pair, segs, sets)
            ]
            if not all(stats) or stats[0][:2] != stats[1][:2]:
                continue
            used.add(key)
            keys.append(stats[0][0])
            frames.append(pair)
            rows.append(
                [
                    dict(
                        xy_m=[p.tolist() for p, d in parts],
                        half_extents_m=[[*d, height / 2] for _, d in parts],
                        min_core=stat[2],
                    )
                    for parts, stat in zip(sets, stats)
                ]
            )
        if len(rows) == 5:
            return dict(
                frames=np.array(frames), box=box, hopper=hopper, ring=ring, empty=empty
            ), dict(
                seed=seed,
                material=total / np.pi,
                height_m=height,
                signatures=keys,
                displays=rows,
                attempted=(batch + 1) * 32,
            )
    raise Reject(f"found {len(rows)} pairs")


def run(dest, base, cell, count, family="ordinary", match_aspect=False):
    folder = dest / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    failed = []
    for j in range(5 * count):
        try:
            arrays, r = layout(base + cell * 10000 + j, cell, family, match_aspect)
        except Reject as e:
            failed.append([base + cell * 10000 + j, str(e)])
            continue
        np.savez_compressed(folder / f"{r['seed']}.npz", **arrays)
        rows.append(r)
        print(r["seed"], r["attempted"], len(rows), flush=True)
        if len(rows) == count:
            break
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=failed)))
    if len(rows) != count:
        raise RuntimeError(failed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    for k in ("base", "cell", "count"):
        p.add_argument(k, type=int)
    p.add_argument(
        "--family", choices=["ordinary", "dominant", "dispersed"], default="ordinary"
    )
    p.add_argument("--match-aspect", action="store_true")
    run(**vars(p.parse_args()))
