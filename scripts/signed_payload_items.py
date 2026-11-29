"""Cross incoming and outgoing claw paths with a physically loaded or empty grasp."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import jepamath_engine
import numpy as np

from destination_items import define_scene
from ending_calibration_items import Ineligible
from hidden_one_items import screened
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Template, load_yaml
from jepatrain.data import downsample
from two_trip_endings import make_bank


def build_item(seed, start, template, limiter):
    routes, _, box, hopper, ring = define_scene(seed, start, template)
    incoming = routes[1]
    lights = [
        light.model_copy(update={"castshadow": False})
        for light in incoming.scene.lights
    ]
    incoming = incoming.model_copy(
        update={"scene": incoming.scene.model_copy(update={"lights": lights})}
    )
    removed = seed % start
    drop = np.asarray(incoming.scene.hopper.center) + np.array([0.060, 0.068])
    minus = incoming.actions[0].model_copy(
        update={
            "src": "box",
            "dst": "hopper",
            "pick_id": removed,
            "drop_xy": tuple(drop),
        }
    )
    outgoing = incoming.model_copy(update={"actions": [minus]})
    idle = incoming.model_copy(update={"actions": []})
    plus, minus, empty = [
        RustBackend(screened(ep), limiter) for ep in (incoming, outgoing, idle)
    ]
    natural = [plus, minus]
    frames = []
    visible = np.zeros((2, 32), int)
    for k in range(32):
        t = k / 4
        for sim in (plus, minus, empty):
            sim.step_to(t)
        limiter.acquire()
        loaded, seg = jepamath_engine.render_batch([sim.eng for sim in natural])
        limiter.acquire()
        blanks, empty_seg = jepamath_engine.render_batch(
            [empty.eng] * 2, empty_claw_sources=[sim.eng for sim in natural]
        )
        loaded, blanks = downsample(loaded, 128), downsample(blanks, 128)
        local = seg[:, :: seg.shape[1] // 128, :: seg.shape[2] // 128]
        if 4 <= k <= 26:
            for i, moved in enumerate((start, removed)):
                visible[i, k] = int(((local[i] == moved + 1) & ~hopper).sum())
                others = (
                    (local[i] > 0) & (local[i] <= start + 1) & (local[i] != moved + 1)
                )
                if (others & ~hopper).any():
                    raise Ineligible("waiting stock visible in a masked region")
                if (k <= 9 or k >= 22) and visible[i, k]:
                    raise Ineligible("payload visible before pickup or after landing")
            s = empty_seg[:, :: seg.shape[1] // 128, :: seg.shape[2] // 128]
            if ((s > 0) & (s <= start + 1) & ~hopper).any():
                raise Ineligible("empty path reveals stationary stock")
        frames.append(np.stack([loaded[0], blanks[0], loaded[1], blanks[1]]))
    q = np.stack(frames, axis=1)
    if min(visible[:, 16]) < 6:
        raise Ineligible("loaded approach has fewer than six visible pixels")
    if ((q[:, 24:27] != q[:1, 24:27]).any(-1) & ~hopper).any() or (
        q[:, :4] != q[:1, :4]
    ).any():
        raise Ineligible("starting or final masked picture differs")
    for a, b in ((0, 1), (2, 3)):
        if ((q[a, 16] != q[b, 16]).any(-1) & ~hopper).sum() < 6:
            raise Ineligible("payload not discriminable on its own path")
    states = [w.frame_state().objects for w in (minus, empty, plus)]
    stock = set(range(start))
    for world, state, want, oid in zip(
        (minus, empty, plus),
        states,
        (stock - {removed}, stock, stock | {start}),
        (removed, None, start),
        strict=True,
    ):
        if {o["id"] for o in state if o["region"] == "box"} != want:
            raise Ineligible("incorrect signed final inventory")
        actions = [
            (e["event"], e["object_id"])
            for e in world.events
            if e["event"] in ("grasp", "release")
        ]
        if actions != ([] if oid is None else [("grasp", oid), ("release", oid)]):
            raise Ineligible("unexpected grasp or release")
    displacement = max(
        (
            np.linalg.norm(np.subtract(state[oid]["pos"], states[1][oid]["pos"]))
            for state, ids in ((states[0], stock - {removed}), (states[2], stock))
            for oid in ids
        ),
        default=0.0,
    )
    if displacement > 1e-5:
        raise Ineligible("original stock disturbed")
    banks = make_bank(
        seed, [minus, empty, plus], states, q[[2, 1, 0]], limiter, allow_empty=True
    )
    if not np.array_equal(banks["box"], box):
        raise ValueError("Box masks differ")
    return dict(
        queries=q, alternatives=banks["alternatives"], hopper=hopper, box=box, ring=ring
    ), dict(
        seed=seed,
        starting_count=start,
        final_counts=[start + 1, start, start - 1, start],
        loaded_pixels_at_4s=visible[:, 16].tolist(),
        max_undisturbed_stock_shift_m=float(displacement),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int, choices=range(4))
    p.add_argument("--per-cell", type=int, default=4)
    p.add_argument("--first", type=int, default=95000000)
    a = p.parse_args()
    out = a.root / f"cell-{a.cell}"
    out.mkdir(exist_ok=True, parents=True)
    t = load_yaml("configs/v4b_small.yaml", Template)
    side, start = ("left", "right")[a.cell % 2], 1 + a.cell // 2
    t = t.model_copy(
        update={"scene": t.scene.model_copy(update={"hopper_sides": (side,)})}
    )
    limiter = RenderLimiter(str(a.root / ".limiter"), 60)
    rows = []
    rejected = Counter()
    for i in range(a.per_cell * 20):
        seed = a.first + a.cell * 10000 + i
        try:
            arrays, row = build_item(seed, start, t, limiter)
        except Ineligible as exc:
            rejected[str(exc)] += 1
            if i < 3:
                print(seed, str(exc), flush=True)
            continue
        path = out / f"{seed}.npz"
        np.savez_compressed(path, **arrays)
        rows.append(
            dict(
                **row,
                cell=a.cell,
                file=str(path.relative_to(a.root)),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        if len(rows) == a.per_cell:
            break
    if len(rows) != a.per_cell:
        raise ValueError(f"Insufficient qualifying layouts: {rejected}")
    (out / "manifest.json").write_text(
        json.dumps(dict(rows=rows, exclusions=rejected), indent=2)
    )
