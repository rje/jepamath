"""Generate closed-box rearrangements while preserving every simulated object and its material."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import jepamath_engine

from c6_items import hopper_px
from ending_calibration_items import episode, Ineligible
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Manifest, Template, load_yaml, sample_episode
from jepagen.spec import Glide
from jepatrain.data import downsample
from reversal_items import box_tokens
from visible_factorial_items import check

TIMES = np.array(
    [
        0.25,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        1.75,
        2.0,
        2.25,
        2.5,
        2.75,
        3.0,
        3.5,
        3.75,
        4.0,
        4.25,
    ]
)


def positions(radii, base, rng):
    stock = []
    bound = np.asarray(base.scene.box.inner_size) / 2 - 0.008
    for j, r in enumerate(radii):
        for _ in range(100):
            xy = rng.uniform(-bound + r, bound - r)
            if all(
                np.linalg.norm(xy - p) > r + radii[i] + 0.022
                for i, p in enumerate(stock)
            ):
                stock.append(xy)
                break
        else:
            raise Ineligible("unable to pack separated cylinders")
    return np.array(stock) + np.array(base.scene.box.center)


def layout(seed, side, template, limiter):
    rng = np.random.default_rng([seed, 1041])
    t = template.model_copy(
        update=dict(scene=template.scene.model_copy(update=dict(hopper_sides=(side,))))
    )
    base = sample_episode(t, Manifest(), "train", seed)
    if not base.objects:
        raise Ineligible("empty palette")
    pivot = 0.34 * base.scene.box.center[0]
    cam = base.scene.camera.model_copy(
        update=dict(
            pos=(pivot + 0.02, -0.16, 0.76), lookat=(pivot, 0.0, 0.03), fovy=45.0
        )
    )
    color = ((0.95, 0.54, 0.12, 1.0), (0.26, 0.90, 0.55, 1.0))[seed % 2]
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
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    # Match total material in the different-count movies. Independently move every rigid cylinder.
    total = rng.uniform(0.0017, 0.0030)
    blanks = RustBackend(episode(base, "empty", []), limiter)
    blanks.step_to(1.0)
    limiter.acquire()
    empty = downsample(jepamath_engine.render_batch([blanks.eng])[0], 128)[0]
    movies = []
    proof = []
    rejected = Counter()
    for count in (3, 4):
        for _ in range(40):
            ratio = rng.uniform(1.4, 1.95)
            v = rng.uniform(0.55, 1.45, count - 1)
            radii = np.sqrt(
                total / ratio * rng.permutation(np.r_[1.0, (ratio - 1) * v / v.sum()])
            )
            try:
                src, dest = positions(radii, base, rng), positions(radii, base, rng)
                if np.min(np.linalg.norm(src - dest, axis=-1)) < 0.032:
                    raise Ineligible("near-identical assigned position")
                ep = episode(
                    base,
                    f"moving-{seed}-{count}",
                    [(p, rad, "box") for p, rad in zip(src, radii, strict=True)],
                )
                gs = [
                    Glide(object_id=i, t_start=1.01, t_end=3.1, to_xy=tuple(xy))
                    for i, xy in enumerate(dest)
                ]
                sim = RustBackend(ep.model_copy(update=dict(glides=gs)), limiter)
                frames = []
                positions_at = []
                mincore = 10000
                for i, time in enumerate(TIMES):
                    sim.step_to(time)
                    limiter.acquire()
                    rgb, seg = jepamath_engine.render_batch([sim.eng])
                    frames.append(downsample(rgb, 128)[0])
                    state = sim.frame_state().objects
                    if set(o["id"] for o in state if o["region"] == "box") != set(
                        range(count)
                    ):
                        raise Ineligible("stock left box")
                    if i < 4 or i >= 12:
                        mincore = min(mincore, check(seg[0], keep, count))
                    positions_at.append([o["pos"][:2] for o in state])
                observed = np.array(positions_at)
                before, after = observed[3], observed[-1]
                moved = np.linalg.norm(after - before, axis=1)
                if (moved < 0.026).any() or np.median(moved) < 0.065:
                    raise Ineligible("insufficient actual rearrangement")
                pair = np.triu_indices(count, 1)
                diff = lambda x: np.linalg.norm(x[pair[0]] - x[pair[1]], axis=-1)
                if np.abs(diff(before) - diff(after)).max() < 0.035:
                    raise Ineligible("relative shape of arrangement unchanged")
                events = [
                    (e["event"], e["object_id"])
                    for e in sim.events
                    if e["event"].startswith("glide_")
                ]
                if Counter(events) != Counter(
                    (kind, i)
                    for kind in ("glide_start", "glide_end")
                    for i in range(count)
                ):
                    raise Ineligible("wrong motion history")
                movies.append(np.stack(frames))
                proof.append(
                    dict(
                        count=count,
                        radii=radii.tolist(),
                        total_footprint_m2=float(np.pi * (radii * radii).sum()),
                        min_core_pixels=mincore,
                        observed_positions=observed.tolist(),
                        median_travel_m=float(np.median(moved)),
                    )
                )
                break
            except Ineligible as exc:
                rejected[str(exc)] += 1
        else:
            raise Ineligible("could not obtain fully visible moving stock")
    return dict(
        queries=np.stack(movies), empty=empty, box=box, hopper=hopper, ring=ring
    ), dict(seed=seed, physical=proof, rejections=rejected)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("cell", type=int, choices=range(4))
    p.add_argument("--quota", type=int, default=4)
    p.add_argument("--first", type=int, default=104000000)
    a = p.parse_args()
    out = a.out / f"cell-{a.cell}"
    out.mkdir(parents=True, exist_ok=True)
    t = load_yaml("configs/v4b_small.yaml", Template)
    lim = RenderLimiter(str(a.out / ".limiter"), 60)
    rows = []
    reject = Counter()
    for j in range(a.quota * 10):
        s = a.first + a.cell * 10000 + j
        try:
            arrays, row = layout(s, ("left", "right")[a.cell % 2], t, lim)
        except Ineligible as exc:
            reject[str(exc)] += 1
            continue
        f = out / f"{s}.npz"
        np.savez_compressed(f, **arrays)
        rows.append(
            dict(
                **row,
                file=str(f.relative_to(a.out)),
                sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
        )
        if len(rows) == a.quota:
            break
    (out / "manifest.json").write_text(json.dumps(dict(rows=rows, exclusions=reject)))
    if len(rows) != a.quota:
        raise RuntimeError(f"Only {len(rows)} qualified layouts")
