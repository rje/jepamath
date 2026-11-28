"""Cross penultimate object position with carry direction; retain two ordinary transfers."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from destination_items import define_scene
from direction_pair_items import TIMES, WaypointEpisode
from ending_calibration_items import Ineligible, render
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Template, load_yaml
from mixed_count_design import digest

LABELS = (0, 1, 0, 1, 0, 1)
NAMES = (
    "near_hopper_return",
    "near_hopper_add",
    "near_box_return",
    "near_box_add",
    "ordinary_return",
    "ordinary_add",
)


def construct(seed, start, template, shadows):
    base, bank, box, mask, ring = define_scene(seed, start, template)
    if not shadows:
        scene = base[0].scene
        scene = scene.model_copy(
            update={
                "lights": [
                    l.model_copy(update={"castshadow": False}) for l in scene.lights
                ]
            }
        )
        base = [ep.model_copy(update={"scene": scene}) for ep in base]
        bank = [ep.model_copy(update={"scene": scene}) for ep in bank]
    ordinary = [
        ep.model_copy(
            update={
                "actions": [
                    ep.actions[0].model_copy(update={"t_start": 0.8, "t_end": 7.0})
                ]
            }
        )
        for ep in base[:2]
    ]
    hp = np.array(ordinary[0].scene.hopper.center)
    axis = np.array(ordinary[1].actions[0].drop_xy) - hp
    rng = np.random.default_rng([seed, 725])
    mid = rng.uniform(0.49, 0.61)
    step = rng.uniform(0.065, 0.095)
    factorial = []
    for before in (mid - step, mid + step):
        for j, sign in enumerate((-1, 1)):
            raw = ordinary[j].model_dump()
            positions = (before - step, before, before + sign * 2 * step)
            raw["carry_waypoints"] = [
                (t, *(hp + x * axis)) for t, x in zip((4.5, 4.75, 5.25), positions)
            ]
            factorial.append(WaypointEpisode.model_validate(raw))
    return factorial + ordinary, bank, box, mask, ring, axis


def direction_pixels(q, mask, box):
    """Movement of the changed-pixel centroid toward the box, using the actual input frames."""
    center = np.argwhere(box.repeat(8, 0).repeat(8, 1)).mean(0)
    scores = []
    for route in q:
        ds = []
        for idx in (19, 20):
            fg = (np.abs(route[idx].astype(float) - route[0]).max(-1) > 10) & ~mask
            if fg.any():
                ds.append(float(np.linalg.norm(np.argwhere(fg).mean(0) - center)))
            else:
                ds.append(None)
        scores.append(ds[0] - ds[1] if None not in ds else None)
    return scores


def make(seed, start, template, lim, shadows):
    episodes, bank, box, mask, ring, axis = construct(seed, start, template, shadows)
    states = []
    for ep, y in zip(episodes, LABELS):
        sim = RustBackend(ep, lim)
        pt = []
        for t in (4.5, 4.75, 5.0, 5.25):
            sim.step_to(t)
            obj = sim.frame_state().objects[start]
            if obj["region"] != "claw":
                raise Ineligible("object not carried at cutoff")
            pt.append(obj["pos"])
        sim.step_to(TIMES[-1])
        objs = sim.frame_state().objects
        if objs[start]["region"] != ("box" if y else "hopper") or any(
            o["region"] != "box" for o in objs[:start]
        ):
            raise Ineligible("unexpected final tray")
        states.append(pt)
    xy = np.array(states)[:, :, :2]
    u = axis / np.linalg.norm(axis)
    delta = (xy[:, 2] - xy[:, 1]) @ u
    if min(delta[:4] * [-1, 1, -1, 1]) < 0.015 or np.ptp(abs(delta[:4])) > 1e-5:
        raise Ineligible("invalid matched motion")
    if not (
        np.allclose(xy[1, 2], xy[2, 2], atol=1e-5, rtol=0)
        and float((xy[2, 1] - xy[0, 1]) @ u) > 0.025
        and delta[5] > 0.025
    ):
        raise Ineligible("invalid spatial crossing")
    q, final, events = render(episodes, TIMES, lim, box)
    for y, ev, end in zip(LABELS, events, final):
        acts = [x for x in ev if x["event"] in ("grasp", "release")]
        if [(x["event"], x["object_id"]) for x in acts] != [
            ("grasp", start),
            ("release", start),
        ] or not acts[0]["t"] < 4.5 < 5.25 < acts[1]["t"]:
            raise Ineligible("incorrect transport")
        if set(end) != set(range(start + y)):
            raise Ineligible("final inventory")
    if not (
        np.array_equal(q[0, :20], q[1, :20]) and np.array_equal(q[2, :20], q[3, :20])
    ):
        raise Ineligible("penultimate history mismatch")
    if not np.array_equal(q[1, 20], q[2, 20]):
        raise Ineligible("shared cutoff image mismatch")
    if min(((q[j, 19] != q[j, 20]).any(-1) & ~mask).sum() for j in range(4)) < 10:
        raise Ineligible("motion not visible outside mask")
    alt, final, _ = render(bank, np.arange(4) / 4 + 0.5, lim, box)
    if list(map(len, final)) != [start] * 4 + [start + 1] * 4:
        raise Ineligible("candidate inventory")
    pix = box.repeat(8, 0).repeat(8, 1)
    for j, y in enumerate(LABELS):
        if (
            min(
                (((q[j, -4:] != a).any(-1).any(0)) & pix).sum()
                for a in alt[4 * y : 4 * y + 4]
            )
            < 6
        ):
            raise Ineligible("near-copy ending")
    data = dict(queries=q, alternatives=alt, box=box, hopper=mask, ring=ring)
    return data, dict(
        toward_box_m=delta.tolist(), pixel_direction=direction_pixels(q, mask, box)
    )


def build(root, cell, count, base):
    start, side = 1 + cell // 2, ("left", "right")[cell % 2]
    t = load_yaml("configs/v4b_small.yaml", Template)
    t = t.model_copy(
        update={"scene": t.scene.model_copy(update={"hopper_sides": (side,)})}
    )
    dest = root / f"cell-{cell}"
    dest.mkdir(exist_ok=True, parents=True)
    lim = RenderLimiter(str(root / ".limiter"), 60)
    rows, rejects = [], Counter()
    for seed in range(base + cell * 10000, base + cell * 10000 + 10 * count):
        try:
            lit, l = make(seed, start, t, lim, True)
            dark, d = make(seed, start, t, lim, False)
        except Ineligible as e:
            rejects[str(e)] += 1
            continue
        if not np.allclose(l["toward_box_m"], d["toward_box_m"], atol=1e-7, rtol=0):
            raise RuntimeError("lighting alters physics")
        p = dest / f"{seed}.npz"
        np.savez_compressed(
            p,
            **{
                light + "_" + k: v
                for light, z in (("lit", lit), ("unshadowed", dark))
                for k, v in z.items()
            },
        )
        rows.append(
            dict(
                seed=seed,
                start=start,
                hopper=side,
                file=str(p.relative_to(root)),
                sha256=digest(p),
                lit=l,
                unshadowed=d,
            )
        )
        if len(rows) == count:
            break
    path = dest / "manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(rows=rows, rejects=rejects)))
    tmp.replace(path)
    print(cell, len(rows), dict(rejects), flush=True)
    if len(rows) != count:
        raise RuntimeError("too few accepted layouts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int, choices=range(4))
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--base", type=int, default=55000000)
    a = p.parse_args()
    torch.set_num_threads(1)
    build(a.root, a.cell, a.count, a.base)
