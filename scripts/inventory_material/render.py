"""Find fully rendered three/four pairs having identical foreground area and perimeter."""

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


def render_layout(seed, cell, required=5, limit=768, shape="cylinder"):
    rng = np.random.default_rng(seed)
    base = scene(seed, cell)
    tray = base.scene.box
    center = np.asarray(tray.center)
    inner = np.asarray(tray.inner_size) / 2
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper

    def make(items, extents=None):
        ep = episode(base, "static", items)
        if extents is not None:
            ep = ep.model_copy(
                update={
                    "objects": [
                        o.model_copy(update={"shape": "box", "size": tuple(size)})
                        for o, size in zip(ep.objects, extents, strict=True)
                    ]
                }
            )
        sim = RustBackend(ep, None)
        sim.step_to(0.75)
        return sim

    blank_sim = make([])
    empty = downsample(jepamath_engine.render_batch([blank_sim.eng])[0], 128)[0]
    # For these fixed-height cylinders total physical volume is proportional to sum(r**2).
    material = (
        rng.uniform(0.054, 0.065) if shape == "cylinder" else rng.uniform(0.045, 0.054)
    ) ** 2
    half_height = 0.009 if shape == "anchored" else 0.022
    if shape == "anchored":
        # Both counts have the same two physical extremes, including their aspect ratios.
        largest = rng.uniform(0.49, 0.60)
        smallest = rng.uniform(0.055, 0.090)
        anchor_aspects = np.exp(rng.uniform(-0.8, 0.8, 2))
    candidates = [defaultdict(list), defaultdict(list)]
    for batch in range(limit // 32):
        sims, meta = [], []
        for i in range(32):
            n = 3 + i % 2
            for _ in range(300):
                if shape == "anchored":
                    middle = 1.0 - largest - smallest
                    fraction = rng.uniform(0.40, 0.60)
                    share = np.array(
                        [largest, smallest, middle]
                        if n == 3
                        else [
                            largest,
                            smallest,
                            middle * fraction,
                            middle * (1 - fraction),
                        ]
                    )
                elif shape == "box":
                    share = rng.dirichlet(np.full(n, 1.5))
                elif n == 4:
                    dominant = rng.uniform(0.56, 0.90)
                    share = rng.permutation(
                        np.r_[dominant, (1 - dominant) * rng.dirichlet([4.0, 4.0, 4.0])]
                    )
                else:
                    share = rng.dirichlet(np.full(n, 5.0))
                r = np.sqrt(share * material)
                if min(r) < 0.008 or max(r) > 0.063:
                    continue
                extents = None
                envelope = r
                if shape != "cylinder":
                    aspect = np.exp(rng.uniform(-1.3, 1.3, n))
                    if shape == "anchored":
                        aspect[:2] = anchor_aspects
                        if n == 3:
                            aspect[2] = np.exp(
                                rng.choice([-1, 1]) * rng.uniform(1.0, 2.1)
                            )
                    extents = np.c_[
                        r * np.sqrt(np.pi * aspect) / 2,
                        r * np.sqrt(np.pi / aspect) / 2,
                        np.full(n, half_height),
                    ]
                    envelope = np.linalg.norm(extents[:, :2], axis=1)
                    if max(envelope) > 0.072:
                        continue
                try:
                    xy = positions(rng, envelope, 0.105, inner)
                except Reject:
                    continue
                break
            else:
                raise ValueError("Unable to place stock")
            sims.append(
                make(
                    [(center + pt, radius, "box") for pt, radius in zip(xy, r)], extents
                )
            )
            rec = dict(radii_m=r.tolist(), xy_m=xy.tolist())
            if extents is not None:
                rec["half_extents_m"] = extents.tolist()
            meta.append(rec)
        rgb, seg = jepamath_engine.render_batch([s.eng for s in sims])
        images = downsample(rgb, 128)
        for i, im in enumerate(images):
            c = i % 2
            n = 3 + c
            ids = seg[i, :: seg.shape[1] // 128, :: seg.shape[2] // 128]
            core = min(int(((ids == j) & keep).sum()) for j in range(1, n + 1))
            mask = (np.abs(im.astype(np.int16) - empty).max(-1) > 10) & keep
            _, components = label(mask, np.ones((3, 3)))
            if core < 8 or components != n:
                continue
            padded = np.pad(mask, 1)
            signature = (
                int(mask.sum()),
                int(sum(np.diff(padded, axis=j).sum() for j in (0, 1))),
            )
            candidates[c][signature].append((im.copy(), dict(meta[i], min_core=core)))
        common = sorted(candidates[0].keys() & candidates[1].keys())
        if len(common) >= required:
            keys = [common[k] for k in rng.choice(len(common), required, replace=False)]
            pairs = [
                [
                    candidates[c][k][rng.integers(len(candidates[c][k]))]
                    for c in range(2)
                ]
                for k in keys
            ]
            return dict(
                frames=np.array([[rec[0] for rec in pair] for pair in pairs]),
                box=box,
                hopper=hopper,
                ring=ring,
                empty=empty,
            ), dict(
                seed=seed,
                material=material,
                height_m=2 * half_height,
                signatures=keys,
                displays=[[rec[1] for rec in pair] for pair in pairs],
                attempted=(batch + 1) * 32,
            )
    raise Reject(f"only {len(common)} distinct matching area/perimeter cells")


def run(dest, base, cell, count, shape="cylinder"):
    folder = dest / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows, errors = [], []
    for j in range(count * 5):
        seed = base + cell * 10000 + j
        try:
            arrays, record = render_layout(
                seed,
                cell,
                shape=shape,
                limit={"box": 1536, "cylinder": 768, "anchored": 2048}[shape],
            )
        except Reject as exc:
            errors.append([seed, str(exc)])
            continue
        np.savez_compressed(folder / f"{seed}.npz", **arrays)
        rows.append(record)
        print(seed, record["attempted"], len(rows), flush=True)
        if len(rows) == count:
            break
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=errors)))
    if len(rows) < count:
        raise RuntimeError(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    for name in ("base", "cell", "count"):
        p.add_argument(name, type=int)
    p.add_argument(
        "--shape", choices=["cylinder", "box", "anchored"], default="cylinder"
    )
    run(**vars(p.parse_args()))
