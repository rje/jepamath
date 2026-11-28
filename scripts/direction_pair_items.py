"""Physically simulated returns and additions with identical endpoint pixels and frame multisets."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from destination_items import define_scene
from ending_calibration_items import Ineligible, render
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Template, load_yaml
from jepagen.spec import Episode
from mixed_count_design import digest


class WaypointEpisode(Episode):
    carry_waypoints: list[tuple[float, float, float]]


TIMES = np.r_[np.arange(32) / 4, np.arange(4) / 4 + 8.5]
CUTOFF = 20


def crossed_routes(routes, near, far):
    queries = []
    for ep, points in zip(routes[:2], ((near, far, near), (far, near, far))):
        action = ep.actions[0].model_copy(update={"t_start": 0.8, "t_end": 7.0})
        raw = ep.model_dump()
        raw["actions"] = [action.model_dump()]
        raw["carry_waypoints"] = [(t, *xy) for t, xy in zip((4.5, 4.75, 5.25), points)]
        queries.append(WaypointEpisode.model_validate(raw))
    return queries


def make(seed, start, template, limiter, shadows):
    routes, bank, box, hopper, ring = define_scene(seed, start, template)
    if not shadows:
        scene = routes[0].scene
        scene = scene.model_copy(
            update={
                "lights": [
                    x.model_copy(update={"castshadow": False}) for x in scene.lights
                ]
            }
        )
        routes = [x.model_copy(update={"scene": scene}) for x in routes]
        bank = [x.model_copy(update={"scene": scene}) for x in bank]
    hp = np.array(routes[0].scene.hopper.center)
    target = np.array(routes[1].actions[0].drop_xy)
    rng = np.random.default_rng([seed, 370])
    midpoint = rng.uniform(0.48, 0.62)
    span = rng.uniform(0.085, 0.14)
    near, far = [
        hp + frac * (target - hp) for frac in (midpoint - span, midpoint + span)
    ]
    queries = crossed_routes(routes, near, far)
    geom = []
    for ep in queries:
        sim = RustBackend(ep, limiter)
        states = []
        for t in (4.5, 4.75, 5.0, 5.25):
            sim.step_to(t)
            obj = sim.frame_state().objects[start]
            if obj["region"] != "claw":
                raise Ineligible("not held at cutoff")
            states.append(obj["pos"])
        sim.step_to(TIMES[-1])
        expected_tray = ep.actions[0].dst
        if sim.frame_state().objects[start]["region"] != expected_tray:
            raise Ineligible("carried object finished outside designated tray")
        geom.append(states)
    pos = np.asarray(geom)
    direction = (target - hp) / np.linalg.norm(target - hp)
    towards = (pos[:, 2, :2] - pos[:, 1, :2]) @ direction
    if not (
        towards[0] < -0.015
        and towards[1] > 0.015
        and np.max(np.abs(pos[0, 2] - pos[1, 2])) < 1e-5
    ):
        raise Ineligible("cutoff geometry")
    q, final, events = render(queries, TIMES, limiter, box)
    for i, ev in enumerate(events):
        acts = [x for x in ev if x["event"] in ("grasp", "release")]
        if [(x["event"], x["object_id"]) for x in acts] != [
            ("grasp", start),
            ("release", start),
        ] or not acts[0]["t"] < 4.5 < 5.25 < acts[1]["t"]:
            raise Ineligible("transfer identity or timing")
        if set(final[i]) != set(range(start + i)):
            raise Ineligible("unexpected final inventory")
    # The two moving frames exchange order. All other observed pixels match, including shadows.
    perm = np.arange(CUTOFF + 1)
    perm[[18, 19]] = perm[[19, 18]]
    if not np.array_equal(q[0, : CUTOFF + 1], q[1, perm]):
        raise Ineligible("observed frame multiset mismatch")
    changed = int(((q[0, 18] != q[0, 19]).any(-1) & ~hopper).sum())
    if changed < 12 or np.array_equal(q[0, 19][~hopper], q[0, 20][~hopper]):
        raise Ineligible("carry not visibly moving")
    alt, positions, _ = render(bank, np.arange(4) / 4 + 0.5, limiter, box)
    if list(map(len, positions)) != [start] * 4 + [start + 1] * 4:
        raise Ineligible("candidate inventory")
    pix = box.repeat(8, 0).repeat(8, 1)
    for i in (0, 1):
        if (
            min(
                (((q[i, -4:] != a).any(-1).any(0)) & pix).sum()
                for a in alt[4 * i : 4 * i + 4]
            )
            < 6
        ):
            raise Ineligible("near-copy ending")
    return dict(queries=q, alternatives=alt, box=box, hopper=hopper, ring=ring), dict(
        motion_pixels=changed, toward_box_m=towards.tolist()
    )


def build(root, cell, count, base):
    start, side = 1 + cell // 2, ("left", "right")[cell % 2]
    t = load_yaml("configs/v4b_small.yaml", Template)
    t = t.model_copy(
        update={"scene": t.scene.model_copy(update={"hopper_sides": (side,)})}
    )
    folder = root / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    lim = RenderLimiter(str(root / ".limiter"), 60)
    rows, rejects = [], Counter()
    for seed in range(base + 10000 * cell, base + 10000 * cell + 8 * count):
        try:
            light, meta = make(seed, start, t, lim, True)
            dark, dm = make(seed, start, t, lim, False)
            if not np.allclose(
                meta["toward_box_m"], dm["toward_box_m"], rtol=0, atol=1e-7
            ):
                raise ValueError("lighting changed motion")
        except Ineligible as exc:
            rejects[str(exc)] += 1
            continue
        path = folder / f"{seed}.npz"
        np.savez_compressed(
            path,
            **{
                f"{l}_{k}": v
                for l, z in (("lit", light), ("unshadowed", dark))
                for k, v in z.items()
            },
        )
        rows.append(
            dict(
                seed=seed,
                start=start,
                hopper=side,
                file=str(path.relative_to(root)),
                sha256=digest(path),
                lit=meta,
                unshadowed=dm,
            )
        )
        if len(rows) == count:
            break
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejects=rejects)))
    print(cell, len(rows), dict(rejects), flush=True)
    if len(rows) != count:
        raise RuntimeError("too few qualifying layouts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--base", type=int, default=54000000)
    a = p.parse_args()
    torch.set_num_threads(1)
    build(a.root, a.cell, a.count, a.base)
