"""Render stationary inventories with the project's physical cylinders and camera."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.ndimage import label
from visible_factorial_items import (
    Manifest,
    Template,
    load_yaml,
    sample_episode,
    box_tokens,
    hopper_px,
    episode,
    RustBackend,
    jepamath_engine,
    downsample,
)
from jepagen.sampler import _project
from inventory_static.layout import indices


class Reject(ValueError):
    pass


def radii(rng, n, k, ratio):
    # Independent targets for total-to-largest and smallest share of non-largest material.
    share = rng.uniform(0.15, 0.33)
    rest = (ratio - 1) * np.array(
        [share, 1 - share]
        if n == 3
        else [share, (1 - share) * 0.46, (1 - share) * 0.54]
    )
    a = np.r_[1, rest]
    factor = (0.94, 1.18)[k // 2] * rng.uniform(0.95, 1.05)
    return 0.0255 * factor * (3 / n) ** 0.25 * np.sqrt(rng.permutation(a) / a.mean())


def positions(rng, r, half, inner):
    for _ in range(96):
        pts = np.empty((len(r), 2))
        for t in np.argsort(-r):
            prev = [j for j in np.argsort(-r)[: np.where(np.argsort(-r) == t)[0][0]]]
            for _ in range(120):
                xy = rng.uniform(-half, half, 2)
                if (abs(xy) + r[t] + 0.004 >= inner).any():
                    continue
                if prev and np.any(
                    np.linalg.norm(pts[prev] - xy, axis=1) < r[prev] + r[t] + 0.012
                ):
                    continue
                pts[t] = xy
                break
            else:
                break
        else:
            return pts
    raise Reject("packing")


def scene(seed, cell):
    template = load_yaml("configs/v4b_small.yaml", Template)
    template = template.model_copy(
        update=dict(
            scene=template.scene.model_copy(
                update=dict(hopper_sides=(("left", "right")[cell % 2],))
            )
        )
    )
    base = sample_episode(template, Manifest(), "train", seed)
    if not base.objects:
        raise Reject("empty palette")
    color = ((0.95, 0.54, 0.12, 1.0), (0.26, 0.90, 0.55, 1.0))[seed % 2]
    pivot = 0.34 * base.scene.box.center[0]
    cam = base.scene.camera.model_copy(
        update=dict(
            pos=(pivot + 0.02, -0.16, 0.76), lookat=(pivot, 0.0, 0.03), fovy=45.0
        )
    )
    base = base.model_copy(
        update=dict(
            objects=[o.model_copy(update=dict(color=color)) for o in base.objects],
            scene=base.scene.model_copy(
                update=dict(
                    camera=cam,
                    lights=[
                        l.model_copy(update=dict(castshadow=False))
                        for l in base.scene.lights
                    ],
                )
            ),
        )
    )
    return base


def gen(seed, cell):
    base = scene(seed, cell)
    cam = base.scene.camera
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    tray = base.scene.box
    origin = np.asarray(tray.center)
    inner = np.asarray(tray.inner_size) / 2
    rng = np.random.default_rng(seed)
    keys, banks, queries = indices()
    scenes = []
    minmove = 1e3
    minsize = 1e3
    for c in range(2):
        n = c + 3
        rr = []
        for g in range(2):
            targets = rng.permutation([1.50, 1.70, 1.90, 2.10]) + rng.uniform(
                -0.04, 0.04, 4
            )
            rr.extend(radii(rng, n, k, targets[k]) for k in range(4))
        rr = np.array(rr)
        rmax = rr.max(0)
        pos = []
        for t in range(8):
            half = (0.089, 0.112)[t % 2]
            for attempt in range(100):
                pts = positions(rng, rmax, half, inner)
                px = (
                    _project(
                        cam,
                        1.0,
                        np.c_[pts + origin, np.full(n, tray.wall_thickness + 0.044)],
                    )
                    * 64
                )
                if t < 4:
                    break
                shifts = []
                for ref, _ in pos[:4]:
                    d = cdist(px, ref)
                    shifts.append(d[linear_sum_assignment(d)].mean())
                if min(shifts) >= 8.05:
                    minmove = min(minmove, min(shifts))
                    break
            else:
                raise Reject("displacement " + str(n))
            pos.append((px, pts))
        minsize = min(
            minsize,
            min(abs(np.sort(a) - np.sort(b)).sum() for a in rr[:4] for b in rr[4:]),
        )
        scenes.append((rr, pos))

    def make(rr, pts):
        ep = episode(
            base, "static", [(origin + xy, r, "box") for r, xy in zip(rr, pts)]
        )
        sim = RustBackend(ep, None)
        sim.step_to(0.75)
        return sim

    empty = make([], [])
    empty = downsample(jepamath_engine.render_batch([empty.eng])[0], 128)[0]
    frames = []
    meta = []
    core = 1e3
    for start in range(0, len(keys), 16):
        batch = []
        for c, p, s, j in keys[start : start + 16]:
            rr, pos = scenes[c]
            xy = pos[p][1].copy()
            if j:
                xy += np.random.default_rng([seed, c, p, j]).uniform(
                    -0.0015, 0.0015, xy.shape
                )
            batch.append(make(rr[s], xy))
            meta.append(dict(radii_m=rr[s].tolist(), xy_m=xy.tolist()))
        rgb, seg = jepamath_engine.render_batch([sim.eng for sim in batch])
        raw = downsample(rgb, 128)
        for off, im in enumerate(raw):
            c, p, s, j = keys[start + off]
            n = c + 3
            ids = seg[off, :: seg.shape[1] // 128, :: seg.shape[2] // 128]
            lo = min(np.sum((ids == i) & keep) for i in range(1, n + 1))
            mask = (abs(im.astype(np.int16) - empty).max(-1) > 10) & keep
            cc, num = label(mask, np.ones((3, 3)))
            areas = np.bincount(cc.ravel())[1:]
            if lo < 8 or (areas >= 3).sum() != n:
                raise Reject(
                    f"readability count{n} pos{int(p>=4)} sizes{int(s>=4)} bank{int(j>0)}"
                )
            core = min(core, lo)
            frames.append(im)
    return dict(
        frames=np.stack(frames), empty=empty, box=box, hopper=hopper, ring=ring
    ), dict(
        seed=seed,
        min_core=int(core),
        min_move=float(minmove),
        min_stock_l1_m=float(minsize),
        meta=meta,
    )


def run(dest, base, cell, num):
    out = dest / f"cell-{cell}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    reject = Counter()
    for idx in range(30 * num):
        seed = base + cell * 10000 + idx
        try:
            a, m = gen(seed, cell)
        except Reject as err:
            reject[str(err)] += 1
            continue
        np.savez_compressed(out / f"{seed}.npz", **a)
        rows.append(m)
        print(seed, len(rows), dict(reject), flush=True)
        if len(rows) == num:
            break
    (out / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=reject)))
    if len(rows) != num:
        raise ValueError(reject)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("base", type=int)
    p.add_argument("cell", type=int)
    p.add_argument("n", type=int)
    a = p.parse_args()
    run(a.dest, a.base, a.cell, a.n)
