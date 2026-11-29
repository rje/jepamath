"""Render same-pickup histories with two equally numerous, spatially different endings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from destination_items import define_scene
from ending_calibration_items import Ineligible, episode, render
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Template, load_yaml
from mixed_count_design import digest


def make(
    seed,
    start,
    template,
    lim,
    *,
    realized=False,
    shadows=True,
    query_transform=None,
    observe=None,
):
    routes, _, box, mask, ring = define_scene(seed, start, template)
    if not shadows:
        scene = routes[0].scene
        scene = scene.model_copy(
            update={
                "lights": [
                    light.model_copy(update={"castshadow": False})
                    for light in scene.lights
                ]
            }
        )
        routes = [route.model_copy(update={"scene": scene}) for route in routes]
    ret, first, shuffle = routes
    move = first.actions[0]
    a = np.asarray(move.drop_xy)
    b = np.asarray(shuffle.actions[0].drop_xy)
    other = first.model_copy(
        update={
            "episode_id": f"alternative-{seed}",
            "actions": [move.model_copy(update={"drop_xy": tuple(b)})],
        }
    )
    queries = [ret, first, other]
    if query_transform is not None:
        queries = [query_transform(q) for q in queries]
    q, pos, events = render(queries, np.arange(32) / 4, lim, box, observe=observe)
    moved = move.pick_id
    if list(map(len, pos)) != [start, start + 1, start + 1]:
        raise Ineligible("ending count")
    if not all(np.array_equal(q[0, :12], movie[:12]) for movie in q[1:]):
        raise Ineligible("different initial pickup")
    if min(np.sum((q[1, k] != q[2, k]).any(-1) & ~mask) for k in [15, 16]) < 6:
        raise Ineligible("paths not visually distinct")
    for ep, ev in zip(queries, events):
        pick = [e for e in ev if e["event"] in ("grasp", "release")]
        if [(e["event"], e["object_id"]) for e in pick] != [
            ("grasp", moved),
            ("release", moved),
        ] or not pick[0]["t"] < 3.75 < 4.75 < pick[1]["t"] < 5.75:
            raise Ineligible("grasp or release")
    gaps = []
    for ep, final, site in [(queries[1], pos[1], a), (queries[2], pos[2], b)]:
        if np.linalg.norm(np.asarray(final[moved][:2]) - site) > (
            0.04 if realized else 0.01
        ):
            raise Ineligible("unintended landing site")
        sim = RustBackend(ep, lim)
        sim.step_to(4.0)
        gap = np.linalg.norm(
            np.asarray(sim.frame_state().objects[moved]["pos"][:2]) - final[moved][:2]
        )
        if gap <= 0.02:
            raise Ineligible("too close to landing site at the approach cutoff")
        gaps.append(float(gap))
    if realized:
        a, b = (np.asarray(final[moved][:2]) for final in pos[1:])
        if np.linalg.norm(a - b) < 0.08:
            raise Ineligible("realized sites closer than 8 cm")
    stock = np.array([o.start_pos[:2] for o in first.objects[:start]])
    radius = first.objects[0].size[0]
    rng = np.random.default_rng([seed, 703])
    # All three alternatives within one jitter draw share identical original objects.
    banks = [[], [], []]
    for j in range(4):
        base_stock = [
            (p, radius, "box") for p in stock + rng.uniform(-0.009, 0.009, stock.shape)
        ]
        shift = rng.uniform(-0.009, 0.009, 2)
        for k, p in enumerate([None, a, b]):
            objects = (
                base_stock if p is None else base_stock + [(p + shift, radius, "box")]
            )
            banks[k].append(episode(first, f"ending-{k}-{j}", objects))
    alts, ap, _ = render(sum(banks, []), np.arange(4) / 4 + 0.5, lim, box)
    if list(map(len, ap)) != [start] * 4 + [start + 1] * 8:
        raise Ineligible("candidate counts")
    pix = box.repeat(8, 0).repeat(8, 1)
    for i in range(3):
        for candidate in alts[4 * i : 4 * i + 4]:
            if (((q[i, -4:] != candidate).any(-1).any(0)) & pix).sum() < 6:
                raise Ineligible("near-copy")
    # Symmetric candidate-only union of changed patches. Compute before looking at model scores.
    changed = (alts[4:8] != alts[8:12]).any(axis=(0, 1, 4))
    union = changed.reshape(16, 8, 16, 8).any(axis=(1, 3)) & box
    if not (1 < int(union.sum()) < int(box.sum())):
        raise Ineligible("uninformative candidate mask")
    return (
        dict(
            queries=q, alternatives=alts, box=box, hopper=mask, ring=ring, union=union
        ),
        gaps,
    )


def build(root, cell):
    start, side = 1 + cell // 2, ("left", "right")[cell % 2]
    t = load_yaml("configs/v4b_small.yaml", Template)
    t = t.model_copy(
        update={"scene": t.scene.model_copy(update={"hopper_sides": (side,)})}
    )
    folder = root / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    lim = RenderLimiter(str(root / ".limiter"), 60)
    rows = []
    rejects = {}
    for seed in range(43000000 + cell * 10000, 43001000 + cell * 10000):
        try:
            z, gaps = make(seed, start, t, lim)
        except Ineligible as e:
            rejects[str(e)] = rejects.get(str(e), 0) + 1
            continue
        p = folder / f"{seed}.npz"
        np.savez_compressed(p, **z)
        rows.append(
            dict(
                seed=seed,
                start=start,
                hopper=side,
                file=str(p.relative_to(root)),
                sha256=digest(p),
                approach_gaps_m=gaps,
                split="test",
            )
        )
        if len(rows) == 32:
            break
    if len(rows) != 32:
        raise ValueError(rejects)
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejects=rejects)))
    print(cell, len(rows), rejects, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("cell", type=int, choices=range(4))
    a = ap.parse_args()
    torch.set_num_threads(1)
    build(a.root, a.cell)
