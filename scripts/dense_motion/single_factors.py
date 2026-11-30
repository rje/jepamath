"""Fully crossed physical single-object interventions for size, shape, paint and position."""

import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label as components
from appearance.frames import view
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from dense_motion.profile_transfer import matched
from instance_discovery.detect import frame_grid
from inventory_material.exact import render_stocks
from inventory_static.model import read
from inventory_static.render import Reject, box_tokens, hopper_px, positions, scene
from learned_contributions.evaluate import draws
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from set_comparison.train import region_features

PAINTS = ((0.95, 0.54, 0.12, 1.0), (0.26, 0.90, 0.55, 1.0))
SHAPES = ("box", "cylinder")
SIZES = (0.012, 0.020)
ORDER = (2, 2, 2, 4)


def layout(seed, c):
    rng = np.random.default_rng(seed)
    base = scene(seed, c)
    xy = positions(
        rng,
        np.full(4, np.sqrt(2) * max(SIZES)),
        0.105,
        np.array(base.scene.box.inner_size) / 2,
    )
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    info = dict(box=box, hopper=hopper, ring=ring)
    keep = window(info)
    empty = render_stocks(base, 0.018, [[]], "box")[0][0]
    ims = []
    ts = []
    for paint, shape in product(PAINTS, SHAPES):
        b = base.model_copy(
            update={
                "objects": [o.model_copy(update={"color": paint}) for o in base.objects]
            }
        )
        parts = []
        for size in SIZES:
            a = size if shape == "box" else 2 * size / np.sqrt(np.pi)
            parts.extend([[(pos, (a, a))] for pos in xy])
        frames = render_stocks(b, 0.018, parts, shape)[0]
        masks = abs(frames.astype(np.int16) - empty).max(-1) > 10
        if (
            (masks.sum((1, 2)) < 12).any()
            or (masks & ~keep).any()
            or any(components(m, np.ones((3, 3)))[1] != 1 for m in masks)
        ):
            raise Reject("unresolved outline")
        ims.extend(frames)
        ts.extend(masks)
    return dict(ims=ims, masks=ts, centers=xy, **info)


@torch.inference_mode()
def cache(root, c):
    home = root.parent
    folder = root / f"cell-{c}"
    folder.mkdir(exist_ok=True, parents=True)
    model = FrozenModels(home)
    units = read(home / "motion-units/units.json")
    nets = [load(home / "thin-motion", s, "thin") for s in (0, 1)]
    rejected = Counter()
    ids = []
    data = {}
    for rank in range(16):
        for attempt in range(200):
            sid = 378_000_000 + c * 200_000 + rank * 1000 + attempt
            try:
                z = layout(sid, c)
            except Reject as exc:
                rejected[str(exc)] += 1
                continue
            break
        else:
            raise RuntimeError((c, rank, rejected))
        ids.append(sid)
        np.savez_compressed(folder / f"{sid}.npz", **z)
        ims = np.stack(z["ims"])
        ms = [m[None] for m in z["masks"]]
        keep = window(z)
        for s in (0, 1):
            det = [
                partition(v, keep)[0] for v in nets[s](torch.from_numpy(ims)).numpy()
            ]
            grid = frame_grid(view(ims, "gray"), z, model.nets[s][0])
            head = model.heads[s]
            for key, vs in (("found", det), ("verified", ms)):
                vals = [
                    float(
                        (
                            head.proj(head.object_net(v) - head.origin)[:, 0].double()
                            / units[str(s)]
                        ).sum()
                    )
                    for v in region_features(grid, vs)
                ]
                data.setdefault(f"{s}_{key}", []).append(np.reshape(vals, ORDER))
            hit = [
                len(p) == 1 and matched(p, t).all()
                for p, t in zip(det, ms, strict=True)
            ]
            data.setdefault(f"{s}_complete", []).append(np.reshape(hit, ORDER))
    (folder / "manifest.json").write_text(
        json.dumps(dict(ids=ids, rejected=dict(rejected))) + "\n"
    )
    np.savez_compressed(root / f"out-{c}.npz", **data)


def summary(root):
    rd = draws(4, 16, 378119)
    d = {}
    for c in range(4):
        with np.load(root / f"out-{c}.npz") as z:
            for k, v in z.items():
                d.setdefault(k, []).append(v)
    scores = {}
    effects = {}
    for s in (0, 1):
        cell = scores[s] = {}
        for label in ("verified", "found"):
            x = np.concatenate(d[f"{s}_{label}"])
            z = cell[label] = {}
            z["condition_means"] = x.mean((0, 4)).tolist()
            for axis, key in enumerate(("paint", "shape", "size", "position"), 1):
                dif = (
                    np.diff(x, axis=axis)
                    if key != "position"
                    else np.stack(
                        [x[..., j] - x[..., i] for i, j in combinations(range(4), 2)],
                        -1,
                    )
                )
                z[key] = q = dict(
                    absolute=describe(abs(dif).reshape(64, -1).mean(1), rd)
                )
                if key != "position":
                    q["signed"] = describe(dif.reshape(64, -1).mean(1), rd)
                if label == "verified":
                    effects.setdefault(key, []).append(q["absolute"])
            interaction = (x[:, 1, 1] - x[:, 0, 1]) - (x[:, 1, 0] - x[:, 0, 0])
            z["paint_shape_interaction"] = describe(
                interaction.reshape(64, -1).mean(1), rd
            )
        cell["detection"] = describe(
            np.concatenate(d[f"{s}_complete"]).reshape(64, -1).mean(1), rd
        )
    eligible = sorted(
        (k for k, v in effects.items() if all(x[0] >= 0.05 and x[1] > 0.03 for x in v)),
        key=lambda k: min(x[0] for x in effects[k]),
        reverse=True,
    )
    (root / "summary.json").write_text(
        json.dumps(dict(systems=scores, eligible=eligible), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summary(a.root)
    else:
        cache(a.root, a.cell)
