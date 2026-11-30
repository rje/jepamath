"""Replay settled physical objects leaving matched stocks, verifying visible inventories at each stop."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from inventory_material.exact import stock_scene
from inventory_static.model import read
from inventory_static.render import (
    Reject,
    RustBackend,
    downsample,
    jepamath_engine,
    scene,
)
from learned_contributions.departures import footprints


def movie(base, spec, first, keep, blank):
    xy = np.asarray(spec["xy_m"])
    sizes = np.asarray(spec["half_extents_m"])
    sim = stock_scene(base, 2 * sizes[0, 2], list(zip(xy, sizes[:, :2], strict=True)))
    sim.step_to(0.75)
    original = downsample(jepamath_engine.render_batch([sim.eng])[0], 128)[0]
    if not np.array_equal(original, first):
        raise Reject("source replay mismatch")
    states = sim.frame_state().objects
    by_id = {o["id"]: o for o in states}
    objects = [
        o.model_copy(
            update=dict(start_pos=by_id[o.id]["pos"], start_quat=by_id[o.id]["quat"])
        )
        for o in sim.ep.objects
    ]
    side = np.array(base.scene.hopper.center)
    order = sorted(
        objects,
        key=lambda o: np.linalg.norm(np.asarray(o.start_pos[:2]) - side),
        reverse=True,
    )
    poses = [list(order)]
    for j in range(len(order), 0, -1):
        old = order[j - 1]
        start = np.asarray(old.start_pos)
        end = np.r_[side, start[2]]
        for t in np.linspace(0, 1, 9)[1:]:
            pos = (1 - t) * start + t * end
            pos[2] += 0.09 * np.sin(np.pi * t)
            poses.append(
                [*order[: j - 1], old.model_copy(update=dict(start_pos=tuple(pos)))]
            )
        poses.append(list(order[: j - 1]))
    engines = [
        RustBackend(
            sim.ep.model_copy(
                update=dict(
                    objects=[o.model_copy(update=dict(id=i)) for i, o in enumerate(q)]
                )
            ),
            None,
        )
        for q in poses
    ]
    frames = []
    for i in range(0, len(engines), 12):
        raw, _ = jepamath_engine.render_batch([p.eng for p in engines[i : i + 12]])
        frames.extend(downsample(raw, 128))
    frames = np.stack(frames)
    frames[:, ~keep] = blank[~keep]
    if not np.array_equal(frames[0, keep], first[keep]):
        raise Reject("posed pixels mismatch")
    if not np.array_equal(frames[-1], blank):
        raise Reject("terminal pixels mismatch")
    prev = None
    for b in range(0, len(frames), 9):
        fg = np.abs(frames[b].astype(np.int16) - blank).max(-1) > 10
        if label(fg, np.ones((3, 3)))[1] != len(objects) - b // 9:
            raise Reject("merged or clipped endpoint")
        if b:
            if not np.array_equal(frames[b], frames[b - 1]):
                raise Reject("exit inside crop")
            if not np.array_equal(frames[b][fg], prev[fg]):
                raise Reject("resident changed")
            if len({im.tobytes() for im in frames[b - 9 : b]}) < 4:
                raise Reject("motion too short")
            resident_pixels = np.all(
                frames[b - 9 : b + 1][:, fg] == frames[b][fg], axis=-1
            ).all(1)
            if not resident_pixels.all():
                raise Reject("resident occluded in flight")
        prev = frames[b]
    parts = footprints(frames)
    if len(parts) != len(objects):
        raise Reject("departure count mismatch")
    return frames


def run(root, family, cell):
    src = root / family / f"cell-{cell}"
    dest = root / "replay" / family / f"cell-{cell}"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    excluded = Counter()
    for row in read(src / "manifest.json")["rows"]:
        sid = row["seed"]
        base = scene(sid, cell)
        with np.load(src / f"{sid}.npz") as z:
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            for j, pair in enumerate(row["displays"]):
                try:
                    films = [
                        movie(base, s, z["frames"][j, k], keep, z["empty"])
                        for k, s in enumerate(pair)
                    ]
                except Reject as e:
                    excluded[str(e)] += 1
                    continue
                material = [
                    sum(8 * np.prod(d) for d in s["half_extents_m"]) for s in pair
                ]
                assert np.isclose(*material)
                stats = []
                for f in films:
                    fg = np.abs(f[0].astype(np.int16) - z["empty"]).max(-1) > 10
                    m = np.pad(fg, 1)
                    stats.append(
                        [
                            int(fg.sum()),
                            int(np.diff(m, axis=0).sum() + np.diff(m, axis=1).sum()),
                        ]
                    )
                assert stats[0] == stats[1] == row["signatures"][j]
                name = f"{sid}-{j}.npz"
                np.savez_compressed(
                    dest / name,
                    **{
                        str(len(spec["xy_m"])): film
                        for spec, film in zip(pair, films, strict=True)
                    },
                    **{k: z[k] for k in ("empty", "ring", "box", "hopper")},
                )
                rows.append(
                    dict(
                        seed=sid,
                        display=j,
                        signature=stats[0],
                        volume=material[0],
                        file=name,
                    )
                )
    (dest / "audit.json").write_text(
        json.dumps(dict(rows=rows, rejected=excluded)) + "\n"
    )
    print(cell, family, len(rows), excluded, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("family")
    p.add_argument("cell", type=int)
    run(**vars(p.parse_args()))
