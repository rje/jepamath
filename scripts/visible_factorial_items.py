"""Render independent number, size and placement-field conditions for visible cylinders."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import jepamath_engine
import numpy as np
from scipy.ndimage import maximum_filter, label

from c6_items import hopper_px
from ending_calibration_items import episode, Ineligible
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Manifest, Template, load_yaml, sample_episode
from jepatrain.data import downsample
from reversal_items import box_tokens

STRUCTURE = np.ones((3, 3), bool)
TIMES = (0.75, 1.0, 1.25, 1.5)


def arrange(base, n, size, field, rng, dominant=False):
    # TSA * mean item area and nominal field area squared / n are independent of n.
    rms = 0.024 * (0.80, 1.20)[size] * (3 / n) ** 0.25
    if dominant:
        # The total footprint relative to the largest object spans the same nominal range at all counts.
        ratio = rng.uniform(1.35, 1.95)
        rest = rng.uniform(0.35, 1.65, n - 1)
        parts = np.r_[1.0, (ratio - 1.0) * rest / rest.sum()]
        radii = np.sqrt(rng.permutation(parts))
    else:
        radii = rng.uniform(0.76, 1.24, n)
    radii *= rms / np.sqrt(np.mean(radii**2))
    half = (0.077, 0.108)[field] * (n / 3) ** 0.25
    tray = base.scene.box
    xy = []
    for rad in radii:
        for _ in range(128):
            p = rng.uniform(-half, half, 2)
            if (np.abs(p) + rad + 0.005 >= np.asarray(tray.inner_size) / 2).any():
                continue
            if all(
                np.linalg.norm(p - prior) > rad + radii[j] + 0.020
                for j, prior in enumerate(xy)
            ):
                xy.append(p)
                break
        else:
            raise Ineligible("world-space packing")
    stock = [
        (np.asarray(tray.center) + p, rad, "box")
        for p, rad in zip(xy, radii, strict=True)
    ]
    return episode(base, "visible-factorial", stock), dict(
        radii_m=radii.tolist(),
        xy_m=np.asarray(xy).tolist(),
        rms_radius_m=rms,
        nominal_field_half_m=half,
    )


def check(seg, keep, n):
    h = seg.shape[0]
    s = h // 128
    ids = np.where((seg > 0) & (seg <= n), seg, 0)
    coarse = ids[::s, ::s]
    # At least three empty displayed pixels separate projected silhouettes. All checks use simulator geometry.
    occupied = []
    for i in range(1, n + 1):
        m = (ids == i).reshape(128, s, 128, s).any((1, 3))
        core = (coarse == i) & keep
        if (
            core.sum() < 8
            or label(core, STRUCTURE)[1] != 1
            or (m & keep).sum() < 0.91 * m.sum()
        ):
            raise Ineligible("small, occluded, or split projected object")
        occupied.append(m & keep)
    taken = np.zeros_like(keep)
    for m in occupied:
        if (taken & m).any():
            raise Ineligible("projected clearance")
        taken |= maximum_filter(m, size=7)
    return int(min(((coarse == i) & keep).sum() for i in range(1, n + 1)))


def build(seed, t, limiter, close_view=False, dominant=False):
    base = sample_episode(t, Manifest(), "train", seed)
    if not base.objects:
        raise Ineligible("empty palette")
    color = ((0.95, 0.54, 0.12, 1.0), (0.26, 0.90, 0.55, 1.0))[seed % 2]
    base = base.model_copy(
        update=dict(
            objects=[o.model_copy(update=dict(color=color)) for o in base.objects],
            scene=base.scene.model_copy(
                update=dict(
                    lights=[
                        l.model_copy(update=dict(castshadow=False))
                        for l in base.scene.lights
                    ]
                )
            ),
        )
    )
    if close_view:
        pivot = 0.34 * base.scene.box.center[0]
        cam = base.scene.camera.model_copy(
            update=dict(
                pos=(pivot + 0.02, -0.16, 0.76), lookat=(pivot, 0.0, 0.03), fovy=45.0
            )
        )
        base = base.model_copy(
            update=dict(scene=base.scene.model_copy(update=dict(camera=cam)))
        )
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    blank = RustBackend(episode(base, "empty", []), limiter)
    empty = []
    for time in TIMES:
        blank.step_to(time)
        limiter.acquire()
        rgb, _ = jepamath_engine.render_batch([blank.eng])
        empty.append(downsample(rgb, 128)[0])
    empty = np.stack(empty)
    keys = [
        (n, s, f, r)
        for n in (2, 3, 4)
        for s in range(2)
        for f in range(2)
        for r in range(5)
    ]
    rngs = {k: np.random.default_rng([seed, *k, 1001]) for k in keys}
    images = {}
    metadata = {}
    reject = Counter()
    for attempt in range(48):
        active = []
        for k in keys:
            if k in images:
                continue
            n, size, field, rep = k
            try:
                ep, meta = arrange(base, n, size, field, rngs[k], dominant)
            except Ineligible as exc:
                reject[str(exc)] += 1
                continue
            active.append((k, RustBackend(ep, limiter), meta, []))
        for time in TIMES:
            if not active:
                break
            for _, sim, _, _ in active:
                sim.step_to(time)
            limiter.acquire()
            rgb, seg = jepamath_engine.render_batch([a[1].eng for a in active])
            small = downsample(rgb, 128)
            survivors = []
            for i, (k, sim, meta, frames) in enumerate(active):
                try:
                    core = check(seg[i], keep, k[0])
                except Ineligible as exc:
                    reject[str(exc)] += 1
                    continue
                meta["min_core_pixels"] = min(meta.get("min_core_pixels", core), core)
                frames.append(small[i].copy())
                survivors.append((k, sim, meta, frames))
            active = survivors
        for k, sim, meta, frames in active:
            if len(frames) != 4:
                raise ValueError("Incomplete visible display")
            if sum(o["region"] == "box" for o in sim.frame_state().objects) != k[0]:
                raise ValueError("Wrong settled inventory")
            images[k] = np.stack(frames)
            metadata[k] = dict(
                count=k[0], size=k[1], field=k[2], replicate=k[3], **meta
            )
        if len(images) == len(keys):
            break
    if len(images) != len(keys):
        raise Ineligible(f"48 proposals exhausted for {len(keys)-len(images)} displays")
    return dict(
        images=np.stack([images[k] for k in keys]).reshape(3, 2, 2, 5, 4, 128, 128, 3),
        empty=empty,
        hopper=hopper,
        ring=ring,
        box=box,
    ), dict(seed=seed, displays=[metadata[k] for k in keys], rejections=dict(reject))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("cell", type=int, choices=range(4))
    p.add_argument("--quota", type=int, default=4)
    p.add_argument("--first", type=int, default=100000000)
    p.add_argument("--close-view", action="store_true")
    p.add_argument("--dominant", action="store_true")
    a = p.parse_args()
    root = a.dest
    out = root / f"cell-{a.cell}"
    out.mkdir(parents=True, exist_ok=True)
    template = load_yaml("configs/v4b_small.yaml", Template)
    template = template.model_copy(
        update=dict(
            scene=template.scene.model_copy(
                update=dict(hopper_sides=(("left", "right")[a.cell % 2],))
            )
        )
    )
    limiter = RenderLimiter(str(root / ".limiter"), 60)
    rows = []
    exclusions = Counter()
    for j in range(a.quota * 12):
        seed = a.first + a.cell * 10000 + j
        try:
            arrays, row = build(seed, template, limiter, a.close_view, a.dominant)
        except Ineligible as exc:
            exclusions[str(exc)] += 1
            print(seed, str(exc), flush=True)
            continue
        path = out / f"{seed}.npz"
        np.savez_compressed(path, **arrays)
        rows.append(
            dict(
                **row,
                file=str(path.relative_to(root)),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        print(seed, len(rows), flush=True)
        if len(rows) == a.quota:
            break
    (out / "manifest.json").write_text(
        json.dumps(dict(rows=rows, exclusions=exclusions), indent=1)
    )
    if len(rows) != a.quota:
        raise RuntimeError(f"Only {len(rows)} qualified layouts")
