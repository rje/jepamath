"""Render two fixed incoming paths crossed with two independent loaded/empty grasps."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import jepamath_engine
import numpy as np

from c6_items import hopper_px
from ending_calibration_items import OFFSETS, Ineligible, episode
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Manifest, Template, load_yaml, sample_episode
from jepagen.spec import Episode, ScreenMove, Transfer
from jepatrain.data import downsample


LOADS = tuple(product((0, 1), repeat=2))
STARTS = (1.0, 6.5)
ENDS = (5.25, 10.75)


def render_layout(
    seed,
    count,
    template,
    limiter,
    *,
    payload_radius=None,
    payload_box=None,
    thin_axis=None,
    ending_observer=None,
):
    base = sample_episode(template, Manifest(), "train", seed)
    if not base.objects:
        raise Ineligible("missing palette")
    rng = np.random.default_rng([seed, 840])
    tray = base.scene.box
    sites = np.asarray(tray.center) + rng.permutation(
        OFFSETS + rng.uniform(-0.005, 0.005, (4, 2))
    )
    pickup = np.asarray(base.scene.hopper.center) + rng.permutation(
        [[-0.05, 0], [0.05, 0]]
    )
    radii = rng.uniform(0.032, 0.041, count + 2)
    if payload_radius is not None:
        radii[count:] = payload_radius
    stock = [(p, r, "box") for p, r in zip(sites[:count], radii[:count], strict=True)]
    stock.extend((p, r, "hopper") for p, r in zip(pickup, radii[count:], strict=True))
    hopper, ring = hopper_px(base, 128, 8)
    lights = [v.model_copy(update={"castshadow": False}) for v in base.scene.lights]
    base = base.model_copy(
        update={
            "clip": base.clip.model_copy(update={"fps": 4, "n_frames": 56}),
            "scene": base.scene.model_copy(update={"lights": lights}),
        }
    )
    up = ScreenMove(kind="screen_raise", t_start=0.80, t_end=0.99)
    down = ScreenMove(kind="screen_lower", t_start=12.6, t_end=12.75)
    moves = [
        Transfer(
            src="hopper",
            dst="box",
            pick_id=count + i,
            drop_xy=tuple(sites[count + i]),
            t_start=STARTS[i],
            t_end=ENDS[i],
        )
        for i in range(2)
    ]
    worlds = []
    for loads in LOADS:
        ep = episode(base, f"two-trip-{seed}-{loads[0]}{loads[1]}", stock)
        if payload_box is not None:
            objects = list(ep.objects)
            for j in range(2):
                x, y = payload_box if j == 0 else payload_box[::-1]
                z = objects[count + j].size[1]
                quat = objects[count + j].start_quat
                if thin_axis is not None:
                    x, y = payload_box
                    z = 0.007
                    eye = np.array(base.scene.camera.pos[:2]) - np.array(
                        base.scene.box.center
                    )
                    yaw = np.arctan2(eye[1], eye[0]) + thin_axis * np.pi / 2
                    quat = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
                objects[count + j] = objects[count + j].model_copy(
                    update={
                        "shape": "box",
                        "start_quat": quat,
                        "size": (x, y, z),
                        "mass": 1200 * 8 * x * y * z,
                        "start_pos": (
                            *objects[count + j].start_pos[:2],
                            base.scene.hopper.wall_thickness + z,
                        ),
                    }
                )
            ep = ep.model_copy(update={"objects": objects})
        actions = [up, *(move for used, move in zip(loads, moves) if used), down]
        worlds.append(
            RustBackend(
                Episode.model_validate(
                    ep.model_copy(update={"actions": actions}).model_dump()
                ),
                limiter,
                hold_hopper_until_grasp=payload_box is not None,
            )
        )
    driver = worlds[-1]
    frames, visible, revealed, trace = [], [], [], []
    max_claw_delta = 0.0
    for k in range(56):
        t = k / 4
        for sim in worlds:
            sim.step_to(t)
        trip = next((i for i in range(2) if STARTS[i] <= t < ENDS[i]), None)
        driver_pos = driver.frame_state().claw_pos
        trace.append(driver_pos)
        deltas = [
            float(np.linalg.norm(np.subtract(w.frame_state().claw_pos, driver_pos)))
            for w in worlds
        ]
        for i, loads in enumerate(LOADS):
            if trip is not None and loads[trip]:
                max_claw_delta = max(max_claw_delta, deltas[i])
        if max_claw_delta > 1e-5:
            raise Ineligible("physical claw follows a different path")
        actual = [i for i, delta in enumerate(deltas) if delta <= 1e-5]
        replay = [i for i in range(4) if i not in actual]
        rgb, masks = [None] * 4, [None] * 4
        for subset, use_driver in ((actual, False), (replay, True)):
            if not subset:
                continue
            overlay = (
                {"empty_claw_sources": [driver.eng] * len(subset)} if use_driver else {}
            )
            limiter.acquire()
            try:
                pixels, labels = jepamath_engine.render_batch(
                    [worlds[i].eng for i in subset], **overlay
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Physical render failed at {t}s for {subset}, pose differences {deltas}"
                ) from exc
            stride = labels.shape[1] // 128
            for i, pic, mask in zip(
                subset,
                downsample(pixels, 128),
                labels[:, ::stride, ::stride],
                strict=True,
            ):
                rgb[i], masks[i] = pic, mask
        masks = np.stack(masks)
        if 4 <= k <= 50 and ((masks > 0) & (masks <= count) & ~hopper).any():
            raise Ineligible("original box stock visible through screen")
        for i, loads in enumerate(LOADS):
            if k == 54:
                ids = [*range(count), *(count + j for j in range(2) if loads[j])]
                revealed.extend(
                    int(((masks[i] == oid + 1) & ~hopper).sum()) for oid in ids
                )
            for j, loaded in enumerate(loads):
                shown = (masks[i] == count + j + 1) & ~hopper
                if (
                    4 <= k <= 50
                    and (not loaded or t < STARTS[j] or t >= ENDS[j])
                    and shown.any()
                ):
                    raise Ineligible(
                        "waiting, empty or landed payload visible outside hopper"
                    )
                if k == (16, 38)[j] and loaded:
                    visible.append(int(shown.sum()))
        frames.append(np.stack(rgb))
    q = np.stack(frames, axis=1)
    if len(visible) != 4 or min(visible) < 3:
        raise Ineligible("loaded trip is difficult to see")
    if not revealed or min(revealed) < 3:
        raise Ineligible("revealed box object is difficult to see")
    if (q[:, :4] != q[:1, :4]).any() or (
        (q[:, 48:51] != q[:1, 48:51]).any(-1) & ~hopper
    ).any():
        raise Ineligible("different initial or final masked observations")
    for first, last, pairs in [(0, 26, ((0, 1), (2, 3))), (26, 51, ((0, 2), (1, 3)))]:
        for a, b in pairs:
            if ((q[a, first:last] != q[b, first:last]).any(-1) & ~hopper).any():
                raise Ineligible("masked footage of one trip depends on the other load")
    for j, t in enumerate((16, 38)):
        for a in range(4):
            for b in range(a + 1, 4):
                same = LOADS[a][j] == LOADS[b][j]
                changed = ((q[a, t] != q[b, t]).any(-1) & ~hopper).sum()
                if same and changed or not same and changed < 6:
                    raise Ineligible(
                        "approach depends on another trip or fails to show this load"
                    )
    settled = [w.frame_state().objects for w in worlds]
    differences = []
    for i, (loads, sim) in enumerate(zip(LOADS, worlds, strict=True)):
        expected = {i for i in range(count)} | {count + j for j in range(2) if loads[j]}
        state = settled[i]
        if {o["id"] for o in state if o["region"] == "box"} != expected:
            raise Ineligible("physical inventory")
        events = [
            (e["event"], e["object_id"])
            for e in sim.events
            if e["event"] in ("grasp", "release")
        ]
        if events != [
            (kind, count + j)
            for j in range(2)
            if loads[j]
            for kind in ("grasp", "release")
        ]:
            raise Ineligible("unexpected grasp or release")
        for oid in expected:
            other = settled[0] if oid < count else settled[-1]
            differences.append(
                float(np.linalg.norm(np.subtract(state[oid]["pos"], other[oid]["pos"])))
            )
    if max(differences) > 1e-5:
        raise Ineligible("a different trip perturbed a settled box object")
    arrays = dict(queries=q, hopper=hopper, ring=ring)
    if payload_radius is not None or payload_box is not None:
        arrays["claw_trace"] = np.asarray(trace)
    if ending_observer is not None:
        arrays.update(ending_observer(worlds, settled, q))
    return arrays, dict(
        seed=seed,
        starting_count=count,
        final_counts=[count + sum(l) for l in LOADS],
        min_payload_pixels=min(visible),
        min_revealed_pixels=min(revealed),
        max_claw_path_error_m=max_claw_delta,
        max_final_stock_difference_m=max(differences),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--per-cell", type=int, default=4)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    limiter = RenderLimiter(str(args.root / ".limiter"), 60)
    template = load_yaml("configs/v4b_small.yaml", Template)
    rows, rejected = [], {}
    for cell in range(4):
        side, n = ("left", "right")[cell % 2], 1 + cell // 2
        spec = template.model_copy(
            update={
                "scene": template.scene.model_copy(update={"hopper_sides": (side,)})
            }
        )
        count = 0
        for offset in range(20 * args.per_cell):
            seed = 84000000 + cell * 10000 + offset
            try:
                arrays, row = render_layout(seed, n, spec, limiter)
            except Ineligible as exc:
                rejected[str(exc)] = rejected.get(str(exc), 0) + 1
                continue
            out = args.root / f"{seed}.npz"
            np.savez_compressed(out, **arrays)
            rows.append(
                dict(
                    **row,
                    side=side,
                    sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                )
            )
            count += 1
            if count == args.per_cell:
                break
        if count != args.per_cell:
            raise ValueError(f"Cell {cell} is short. Reasons {rejected}")
    (args.root / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=rejected), indent=2)
    )
