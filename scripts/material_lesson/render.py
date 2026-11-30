"""Replay matched cylinder motion with independently varied physical materials."""

import argparse, colorsys, json
from pathlib import Path
import numpy as np
from inventory_static.render import Reject
from cylinder_spacing.render import geometry
from motion_grouping.render import render_paths, motion_target
from palette_transfer.render import OBJECTS, TRAYS

FRESH_OBJECTS = ((0.95, 0.88, 0.32, 1.0), (0.32, 0.79, 0.97, 1.0))
FRESH_TRAYS = ((0.38, 0.17, 0.44, 1.0), (0.32, 0.39, 0.12, 1.0))


def material(rng, excluded, srange, vrange):
    avoid = np.array([colorsys.rgb_to_hsv(*rgb[:3])[0] for rgb in excluded])
    for _ in range(100):
        hue = rng.random()
        if np.min(abs((hue - avoid + 0.5) % 1 - 0.5)) > 15 / 360:
            return (
                *colorsys.hsv_to_rgb(hue, rng.uniform(*srange), rng.uniform(*vrange)),
                1.0,
            )
    raise AssertionError("No hue outside the reserved neighborhoods")


def run(source, dest, cell):
    source = source / "wide" / f"cell-{cell}"
    rows = json.loads((source / "manifest.json").read_text())["rows"]
    assert len(rows) % 4 == 0
    folder = dest / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    assignments = {}
    rng = np.random.default_rng(203452 + cell)
    for n in range(2, 6):
        group = [r["seed"] for r in rows if r["objects"] == n]
        # The 32-layout pilot has two examples per count and cell. Offset its strata across cells.
        kinds = (np.arange(len(group)) + 2 * cell + n) % 4
        rng.shuffle(kinds)
        assignments.update(zip(group, kinds, strict=True))
    records = []
    failures = 0
    for row in rows:
        seed = row["seed"]
        n = row["objects"]
        kind = int(assignments[seed])
        base, xy, _, rad, _ = geometry(seed, cell, n)
        paths = np.asarray(row["paths"]) + xy[:, None]
        dims = np.repeat(rad[:, None], 2, axis=1)
        gen = np.random.default_rng(330991 + seed)
        with np.load(source / f"{seed}.npz") as original:
            old = original["clips"]
            old_refs = original["reference"]
            for attempt in range(128):
                obj = material(gen, OBJECTS + FRESH_OBJECTS, (0.38, 0.87), (0.72, 0.99))
                tray = material(gen, TRAYS + FRESH_TRAYS, (0.45, 0.83), (0.23, 0.59))
                objects = (
                    [o.model_copy(update=dict(color=obj)) for o in base.objects]
                    if kind & 1
                    else base.objects
                )
                sc = (
                    base.scene.model_copy(
                        update=dict(
                            box=base.scene.box.model_copy(update=dict(color=tray))
                        )
                    )
                    if kind & 2
                    else base.scene
                )
                new = base.model_copy(update=dict(objects=objects, scene=sc))
                try:
                    data, stats = render_paths(new, seed, xy, dims, paths, "cylinder")
                except Reject:
                    failures += 1
                    continue
                refs = data["reference"]
                miou = (refs & old_refs).sum((1, 2)) / (refs | old_refs).sum((1, 2))
                if miou.min() < 0.70:
                    failures += 1
                    continue
                break
            else:
                raise ValueError(f"Could not qualify a new palette for {seed}")
            ng = float(np.mean(np.any(data["clips"] != old, axis=-1)))
            if kind == 0:
                assert np.array_equal(data["clips"], old)
            else:
                assert ng > 0
            assert (
                data["clips"].shape == old.shape
                and not (
                    np.stack([motion_target(c) for c in data["clips"]]).sum(0) > 1
                ).any()
            )
            np.savez_compressed(folder / f"{seed}.npz", **data)
            records.append(
                dict(
                    seed=seed,
                    objects=n,
                    kind=kind,
                    object_rgba=list(objects[0].color),
                    tray_rgba=list(sc.box.color),
                    motion=stats["measures"],
                    minimum_reference_iou=float(miou.min()),
                    changed_fraction=ng,
                    attempts=attempt + 1,
                )
            )
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=records, rejected_colors=failures))
    )
    print(cell, len(records), failures, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("cell", type=int)
    run(**vars(p.parse_args()))
