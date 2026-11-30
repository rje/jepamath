"""Render real motion on fixed paths before and after changing surface reflectance."""

import argparse
import colorsys
import json
from collections import Counter
from pathlib import Path
import numpy as np
from dense_motion.data import window
from inventory_static.model import read
from inventory_static.render import Reject, positions, scene
from motion_grouping.footprints import motion_target
from motion_grouping.render import path, render_paths
from palette_transfer.render import OBJECTS, TRAYS


def reflectance(rng):
    excluded = np.asarray([v[:3] for v in (*OBJECTS, *TRAYS)])
    for _ in range(200):
        rgb = colorsys.hsv_to_rgb(
            rng.random(), rng.uniform(0.18, 0.93), rng.uniform(0.35, 0.97)
        )
        if np.linalg.norm(excluded - rgb, axis=1).min() >= 0.10:
            return (*rgb, 1.0)
    raise Reject("paint exclusion")


def make(sid, c, n, shape, palette):
    rng = np.random.default_rng([sid, 371219])
    base = scene(sid, c)
    box = base.scene.box
    inner = np.array(box.inner_size) / 2
    dim = rng.uniform(0.011, 0.026, n)
    if shape == "box":
        ratio = np.exp(rng.uniform(-1.7, 1.7, n))
        dims = np.stack((dim * np.sqrt(ratio), dim / np.sqrt(ratio)), 1)
    else:
        dims = np.repeat(dim[:, None], 2, axis=1)
    xy = positions(rng, np.linalg.norm(dims, axis=1), 0.105, inner)
    paths = [path(rng, xy, dims, j, inner) for j in range(n)]
    obj = reflectance(rng)
    tray = reflectance(rng)
    other = base
    if palette in ("object", "both"):
        other = other.model_copy(
            update=dict(
                objects=[o.model_copy(update=dict(color=obj)) for o in other.objects]
            )
        )
    if palette in ("tray", "both"):
        other = other.model_copy(
            update=dict(
                scene=other.scene.model_copy(
                    update=dict(box=box.model_copy(update=dict(color=tray)))
                )
            )
        )
    clips = []
    for b in (base, other):
        z, r = render_paths(b, sid, xy, dims, paths, shape)
        m = np.stack([motion_target(f) for f in z["clips"]])
        if (
            min(v["iou"] for v in r["measures"]) < 0.98
            or (m.sum(0) > 1).any()
            or (m & ~window(z)).any()
        ):
            raise Reject("motion support")
        clips.append((z, m))
    (a, ta), (b, tb) = clips
    ov = (ta & tb).sum((1, 2)) / (ta | tb).sum((1, 2))
    if ov.min() < 0.85:
        raise Reject("cross-paint footprint")
    if np.array_equal(a["clips"][:, 0], b["clips"][:, 0]):
        raise Reject("invisible paint change")
    return dict(
        original=a["clips"],
        paint=b["clips"],
        box=a["box"],
        hopper=a["hopper"],
        ring=a["ring"],
    ), dict(
        seed=sid,
        n=n,
        shape=shape,
        palette=palette,
        object_rgb=obj[:3],
        tray_rgb=tray[:3],
        min_iou=float(ov.min()),
    )


def run(root, c):
    qualifies = read(root.parent / "count-color/summary.json")["qualifies"]
    if not qualifies:
        return
    folder = root / "fit" / f"cell-{c}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    rejected = Counter()
    for slot in range(96):
        n = 2 + slot % 4
        shape = ("box", "cylinder")[(slot // 4) % 2]
        palette = ("object", "tray", "both")[(slot // 8 + c) % 3]
        for attempt in range(600):
            sid = 371000000 + c * 200000 + slot * 1000 + attempt
            try:
                z, r = make(sid, c, n, shape, palette)
            except Reject as exc:
                rejected[str(exc)] += 1
                continue
            np.savez_compressed(folder / f"{sid}.npz", **z)
            rows.append(r)
            break
        else:
            raise RuntimeError((c, slot, rejected))
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(rejected))) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("c", type=int)
    run(**vars(p.parse_args()))
