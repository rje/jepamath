"""Build disjoint, balanced single-movie destination probe scenes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from c6_items import hopper_px
from ending_calibration_items import OFFSETS, Ineligible, episode, render
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Manifest, Template, load_yaml, sample_episode
from jepagen.spec import Transfer
from mixed_count_design import digest
from reversal_items import box_tokens


def define_scene(seed, start, template):
    base = sample_episode(template, Manifest(), "train", seed)
    if not base.objects:
        raise Ineligible("empty palette")
    rng = np.random.default_rng([seed, 870])
    sites = np.array(base.scene.box.center) + rng.permutation(
        OFFSETS + rng.uniform(-0.006, 0.006, (4, 2))
    )
    hopper = np.array(base.scene.hopper.center)
    radius = rng.uniform(0.033, 0.047)

    def stock(xy):
        return [(p, radius, "box") for p in xy]

    initial = stock(sites[:start]) + [(hopper, radius, "hopper")]
    routes = [
        ("hopper", "hopper", start, hopper + [0.055, 0.05]),
        ("hopper", "box", start, sites[start]),
        ("box", "box", start - 1, sites[start + 1]),
    ]
    queries = []
    box = box_tokens(base)
    mask, ring = hopper_px(base, 128, 8)
    for i, (src, dst, obj, drop) in enumerate(routes):
        action = Transfer(
            src=src, dst=dst, pick_id=obj, drop_xy=tuple(drop), t_start=1, t_end=5.25
        )
        ep = episode(base, f"query-{seed}-{i}", initial, action)
        queries.append(ep)
    bank = []
    for n in (start, start + 1):
        for j in range(4):
            jitter = rng.uniform(-0.009, 0.009, (n, 2))
            bank.append(episode(base, f"candidate-{n}-{j}", stock(sites[:n] + jitter)))
    return queries, bank, box, mask, ring


def make(seed, start, template, limit):
    queries, bank, box, mask, ring = define_scene(seed, start, template)
    for ep in queries[:2]:
        sim = RustBackend(ep, limit)
        sim.step_to(3.75)
        at_cut = sim.frame_state().objects
        if (
            any(at_cut[j]["region"] != "box" for j in range(start))
            or at_cut[ep.actions[0].pick_id]["pos"][2] <= 0.12
        ):
            raise Ineligible("shared pickup not airborne over unchanged stock")
    q, pos, events = render(queries, np.arange(32) / 4, limit, box)
    counts = [start, start + 1, start]
    if list(map(len, pos)) != counts:
        raise Ineligible("final inventory")
    for ev, ep in zip(events, queries):
        obj = ep.actions[0].pick_id
        actions = [e for e in ev if e["event"] in ("grasp", "release")]
        if [(e["event"], e["object_id"]) for e in actions] != [
            ("grasp", obj),
            ("release", obj),
        ]:
            raise Ineligible("pickup identity")
        if not actions[0]["t"] < 3.75 < actions[1]["t"] < 5.75:
            raise Ineligible("cutoff timing")
    if not np.array_equal(q[0, :12], q[1, :12]) or not np.array_equal(
        q[0, :4], q[2, :4]
    ):
        raise Ineligible("different starting movies")
    if ((q[0, 15] != q[1, 15]).any(-1) & ~mask).sum() < 6:
        raise Ineligible("routes not visibly divergent")
    a, bp, _ = render(bank, np.arange(4) / 4 + 0.5, limit, box)
    if list(map(len, bp)) != [start] * 4 + [start + 1] * 4:
        raise Ineligible("candidate inventory")
    pix = box.repeat(8, 0).repeat(8, 1)
    for i, n in enumerate(counts):
        for candidate in a[4 * (n - start) : 4 * (n - start + 1)]:
            if (((q[i, -4:] != candidate).any(-1).any(0)) & pix).sum() < 6:
                raise Ineligible("near-identical legal ending")
    return dict(queries=q, alternatives=a, box=box, hopper=mask, ring=ring)


def build(root, split, cell):
    start, side = 1 + cell // 2, ("left", "right")[cell % 2]
    template = load_yaml("configs/v4b_small.yaml", Template)
    template = template.model_copy(
        update={"scene": template.scene.model_copy(update={"hopper_sides": (side,)})}
    )
    folder = root / f"{split}-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    limit = RenderLimiter(str(root / ".limiter"), 60)
    first = 31000000 + (split == "test") * 1000000 + cell * 10000
    count = 16 if split == "fit" else 32
    rows = []
    rejects = {}
    for seed in range(first, first + count * 30):
        try:
            arrays = make(seed, start, template, limit)
        except Ineligible as exc:
            rejects[str(exc)] = rejects.get(str(exc), 0) + 1
            continue
        path = folder / f"{seed}.npz"
        np.savez_compressed(path, **arrays)
        rows.append(
            dict(
                seed=seed,
                start=start,
                hopper=side,
                split=split,
                file=str(path.relative_to(root)),
                sha256=digest(path),
            )
        )
        if len(rows) == count:
            break
    if len(rows) != count:
        raise RuntimeError(f"insufficient eligible scenes: {rejects}")
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejects=rejects), indent=1)
    )
    print(split, cell, len(rows), rejects, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("split", choices=("fit", "test"))
    ap.add_argument("cell", type=int, choices=range(4))
    args = ap.parse_args()
    torch.set_num_threads(1)
    build(args.root, args.split, args.cell)
