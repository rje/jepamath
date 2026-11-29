"""Visible quantity choices across independently arranged, material-matched cuboids."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import jepamath_engine
import numpy as np
from scipy.ndimage import binary_dilation, label

from c6_items import hopper_px
from ending_calibration_items import Ineligible, episode
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Manifest, Template, load_yaml, sample_episode
from jepatrain.data import downsample
from reversal_items import box_tokens


# Common largest, one replaced piece, two replacements, optional common smallest.
SHAPES = (
    ((2, 14), (2, 12), ((3, 4), (3, 4)), (2, 2)),
    ((3, 17), (3, 15), ((3, 3), (6, 6)), (2, 2)),
    ((3, 20), (3, 18), ((4, 6), (5, 6)), (3, 3)),
    ((4, 23), (4, 21), ((4, 5), (8, 8)), (3, 3)),
)
STRUCTURE = np.ones((3, 3), dtype=bool)


def sets(family, lower, length):
    big, mid, split, tiny = SHAPES[family]
    common = [big] if lower == 2 else [big, tiny]
    arrays = [
        np.asarray(common + part, dtype=float) * length / big[1]
        for part in ([mid], list(split))
    ]
    a, b = arrays
    for statistic in (
        lambda x: x.prod(1).sum(),
        lambda x: x.sum(),
        lambda x: x.prod(1).max(),
    ):
        if not np.isclose(statistic(a), statistic(b), rtol=1e-12, atol=0):
            raise ValueError("Mismatched physical alternatives")
    if lower == 3 and not np.isclose(a.prod(1).min(), b.prod(1).min()):
        raise ValueError("The common minimum should be preserved")
    return arrays


def arrange(base, dimensions, rng):
    tray = base.scene.box
    locations = []
    radii = np.linalg.norm(dimensions, axis=1) / 2
    for i, radius in enumerate(radii):
        half = np.asarray(tray.inner_size) / 2 - radius - 0.008
        for _ in range(64):
            xy = np.asarray(tray.center) + rng.uniform(-half, half)
            if all(
                np.linalg.norm(xy - other) > radius + radii[j] + 0.012
                for j, other in enumerate(locations)
            ):
                locations.append(xy)
                break
        else:
            raise Ineligible("packing")
    ep = episode(base, "visible-number", [(xy, 0.02, "box") for xy in locations])
    objects = []
    for o, (w, d) in zip(ep.objects, dimensions, strict=True):
        half_z = 0.011
        yaw = rng.uniform(-np.pi, np.pi) / 2
        objects.append(
            o.model_copy(
                update=dict(
                    shape="box",
                    size=(w / 2, d / 2, half_z),
                    mass=1200 * w * d * 2 * half_z,
                    start_quat=(np.cos(yaw), 0.0, 0.0, np.sin(yaw)),
                    start_pos=(*o.start_pos[:2], tray.wall_thickness + half_z + 0.001),
                )
            )
        )
    return ep.model_copy(update={"objects": objects})


def capture(ep, limiter, box, clear_mask=None):
    sim = RustBackend(ep, limiter)
    pix = box.repeat(8, 0).repeat(8, 1)
    frames = []
    for t in (0.75, 1.0, 1.25, 1.5):
        sim.step_to(t)
        limiter.acquire()
        rgb, seg = jepamath_engine.render_batch([sim.eng])
        frames.append(downsample(rgb, 128)[0])
        mask = seg[0, :: seg.shape[1] // 128, :: seg.shape[2] // 128]
        if clear_mask is not None:
            full = seg[0]
            stride = full.shape[0] // 128
            previous = np.zeros_like(clear_mask)
            for obj in ep.objects:
                footprint = (
                    (full == obj.id + 1).reshape(128, stride, 128, stride).any((1, 3))
                )
                core = (mask == obj.id + 1) & clear_mask
                support = footprint & clear_mask
                if (
                    core.sum() < 8
                    or support.sum() < 0.9 * footprint.sum()
                    or label(core, STRUCTURE)[1] != 1
                ):
                    raise Ineligible("unmasked object projection")
                expanded = binary_dilation(support, STRUCTURE)
                if (previous & expanded).any():
                    raise Ineligible("two-pixel projection gap")
                previous |= expanded
        objects = (mask > 0) & (mask <= len(ep.objects)) & pix
        if any(((mask == obj.id + 1) & pix).sum() < 6 for obj in ep.objects):
            raise Ineligible("small or hidden projection")
        if label(objects, STRUCTURE)[1] != len(ep.objects):
            raise Ineligible("touching or disconnected projections")
    if sum(obj["region"] == "box" for obj in sim.frame_state().objects) != len(
        ep.objects
    ):
        raise Ineligible("outside box")
    return np.stack(frames)


def render_layout(seed, cell, template, limiter, clear=False):
    base = sample_episode(template, Manifest(), "train", seed)
    if not base.objects:
        raise Ineligible("missing palette")
    if clear:
        color = ((0.95, 0.54, 0.12, 1.0), (0.26, 0.90, 0.55, 1.0))[seed % 2]
        base = base.model_copy(
            update={
                "objects": [o.model_copy(update={"color": color}) for o in base.objects]
            }
        )
    lights = [v.model_copy(update={"castshadow": False}) for v in base.scene.lights]
    base = base.model_copy(
        update={"scene": base.scene.model_copy(update={"lights": lights})}
    )
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    rng = np.random.default_rng([seed, 911])
    empty = capture(episode(base, "empty-box", []), limiter, box)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    all_images = []
    records = []
    exclusions = Counter()
    for lower in (2, 3):
        families = rng.choice(len(SHAPES), 2, replace=False)
        lengths = [rng.uniform(0.076, 0.085), rng.uniform(0.100, 0.111)]
        if cell >= 2:
            lengths.reverse()
        pair = []
        for group, (family, length) in enumerate(zip(families, lengths, strict=True)):
            for dims in sets(family, lower, length):
                for rep in range(1 if group == 0 else 4):
                    for attempt in range(64):
                        try:
                            q = capture(
                                arrange(base, dims, rng),
                                limiter,
                                box,
                                keep if clear else None,
                            )
                            break
                        except Ineligible as exc:
                            exclusions[str(exc)] += 1
                    else:
                        raise Ineligible("no geometrically qualified rendering")
                    diff = (
                        np.abs(q[-1].astype(np.int16) - empty[-1]).max(-1) > 10
                    ) & keep
                    components, n = label(diff, STRUCTURE)
                    pixels = np.bincount(components.ravel(), minlength=n + 1)[1:]
                    ys, xs = np.nonzero(diff)
                    edge_count = int(
                        np.count_nonzero(np.diff(np.pad(diff, 1), axis=0))
                        + np.count_nonzero(np.diff(np.pad(diff, 1), axis=1))
                    )
                    records.append(
                        dict(
                            lower=lower,
                            count=len(dims),
                            source=("query", "candidate")[group],
                            example=rep,
                            family=int(family),
                            length_m=length,
                            area_m2=float(dims.prod(1).sum()),
                            perimeter_m=float(2 * dims.sum()),
                            min_object_area=float(dims.prod(1).min()),
                            max_object_area=float(dims.prod(1).max()),
                            rgb_components=int((pixels >= 3).sum()),
                            rgb_area=int(diff.sum()),
                            rgb_perimeter=edge_count,
                            rgb_span=int(np.ptp(xs) + np.ptp(ys)) if len(xs) else 0,
                        )
                    )
                    pair.append(q)
        all_images.append(pair)
    return dict(
        images=np.asarray(all_images), box=box, hopper=hopper, ring=ring, empty=empty
    ), dict(
        seed=seed,
        cell=cell,
        observations=records,
        rendering_rejections=dict(exclusions),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int, choices=range(4))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--clear", action="store_true")
    a = p.parse_args()
    folder = a.root / f"cell-{a.cell}"
    folder.mkdir(parents=True, exist_ok=True)
    limiter = RenderLimiter(str(a.root / ".limiter"), 60)
    t = load_yaml("configs/v4b_small.yaml", Template)
    t = t.model_copy(
        update={
            "scene": t.scene.model_copy(
                update={"hopper_sides": (("left", "right")[a.cell % 2],)}
            )
        }
    )
    quota = 4 if a.pilot else 64
    rows = []
    fail = Counter()
    for i in range(quota * 10):
        seed = (
            ((91 if a.pilot else 92) + 2 * int(a.clear)) * 1_000_000
            + a.cell * 10_000
            + i
        )
        try:
            arrays, row = render_layout(seed, a.cell, t, limiter, a.clear)
        except Ineligible as exc:
            fail[str(exc)] += 1
            continue
        f = folder / f"{seed}.npz"
        np.savez_compressed(f, **arrays)
        rows.append(
            dict(
                **row,
                file=str(f.relative_to(a.root)),
                sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
        )
        if len(rows) == quota:
            break
    if len(rows) != quota:
        raise ValueError(f"Cell incomplete: {fail}")
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, layout_exclusions=fail), indent=2)
    )
