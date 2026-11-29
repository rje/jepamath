"""Cross a real incoming claw path with a loaded or empty grasp behind a screen."""

import argparse
import json
from pathlib import Path

import jepamath_engine
import numpy as np
import torch

from ending_calibration_items import Ineligible
from hidden_one_items import screened
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Template, load_yaml
from jepagen.spec import Transfer
from jepatrain.data import downsample
from mixed_count_design import digest
from screened_motion_memory import direction
from site_choice_items import make


def build_item(seed, start, template, limit):
    episodes = []

    def register(ep):
        ep = screened(ep)
        episodes.append(ep)
        return ep

    z, _ = make(
        seed,
        start,
        template,
        limit,
        realized=True,
        shadows=False,
        query_transform=register,
    )
    loaded = [RustBackend(ep, limit) for ep in episodes[1:]]
    static_ep = episodes[1].model_copy(
        update={
            "actions": [a for a in episodes[1].actions if not isinstance(a, Transfer)]
        }
    )
    empty = RustBackend(static_ep, limit)
    sources = [s.eng for s in loaded]
    hopper = z["hopper"]
    empty_frames, visible = [], []
    for k in range(32):
        for sim in [*loaded, empty]:
            sim.step_to(k / 4)
        limit.acquire()
        rgb, seg = jepamath_engine.render_batch(sources)
        if not np.array_equal(downsample(rgb, 128), z["queries"][1:, k]):
            raise ValueError(
                "Loaded replay differs from the ordinary screened transfer"
            )
        limit.acquire()
        rgb, empty_seg = jepamath_engine.render_batch(
            [empty.eng] * 2, empty_claw_sources=sources
        )
        stride = seg.shape[1] // 128
        if ((empty_seg[:, ::stride, ::stride] == start + 1) & ~hopper).any():
            raise Ineligible("ungrasped payload visible outside masked hopper")
        empty_frames.append(downsample(rgb, 128))
        if k == 16:
            visible = (
                ((seg[:, ::stride, ::stride] == start + 1) & ~hopper)
                .sum(axis=(1, 2))
                .tolist()
            )
    empty_q = np.stack(empty_frames, axis=1)
    loaded_q = z["queries"][1:]
    if (
        any(
            o["region"] != ("hopper" if o["id"] == start else "box")
            for o in empty.frame_state().objects
        )
        or empty.events
    ):
        raise ValueError("Empty grasp changed the inventory or generated a transfer")
    if any(s.frame_state().objects[start]["region"] != "box" for s in loaded):
        raise ValueError("Loaded placement failed")
    original_stock = np.asarray([o["pos"] for o in empty.frame_state().objects[:start]])
    stock_shift = max(
        np.linalg.norm(
            np.asarray([o["pos"] for o in sim.frame_state().objects[:start]])
            - original_stock,
            axis=1,
        ).max()
        for sim in loaded
    )
    if stock_shift > 1e-5:
        raise Ineligible("placing the payload disturbed an original box object")
    difference = (loaded_q != empty_q).any(-1) & ~hopper
    if difference[:, :12].any() or difference[:, 24:27].any():
        raise Ineligible("masked initial or final screened views differ")
    if min(visible) < 3 or difference[:, 16].sum(axis=(1, 2)).min() < 6:
        raise Ineligible("payload not visibly discriminable on approach")
    # Each row has the same complete claw path and candidate bank across grasp conditions.
    queries = np.stack((loaded_q, empty_q))
    scores = [
        [direction(movie, hopper, z["box"]) for movie in group] for group in queries
    ]
    return dict(
        queries=queries,
        alternatives=z["alternatives"],
        hopper=hopper,
        box=z["box"],
        ring=z["ring"],
    ), dict(
        payload_pixels=visible,
        changed_approach_pixels=difference[:, 16].sum(axis=(1, 2)).tolist(),
        rgb_motion_pixels=scores,
        max_stock_difference_m=float(stock_shift),
    )


def build(root, count, first=76000000, cells=range(4)):
    if count < 1 or count * 10 > 10000:
        raise ValueError("Requested count exceeds the independent seed block")
    root.mkdir(exist_ok=True, parents=True)
    limit = RenderLimiter(str(root / ".limiter"), 60)
    base = load_yaml("configs/v4b_small.yaml", Template)
    rows, exclusions = [], {}
    for cell in cells:
        side, start = ("left", "right")[cell % 2], 1 + cell // 2
        template = base.model_copy(
            update={"scene": base.scene.model_copy(update={"hopper_sides": (side,)})}
        )
        accepted = 0
        for seed in range(first + cell * 10000, first + cell * 10000 + count * 10):
            try:
                arrays, checks = build_item(seed, start, template, limit)
            except Ineligible as exc:
                exclusions[str(exc)] = exclusions.get(str(exc), 0) + 1
                continue
            path = root / f"{seed}.npz"
            np.savez_compressed(path, **arrays)
            rows.append(dict(seed=seed, cell=cell, sha256=digest(path), **checks))
            accepted += 1
            if accepted == count:
                break
        if accepted != count:
            raise ValueError(f"Insufficient qualifying layouts in cell {cell}")
    (root / "manifest.json").write_text(
        json.dumps(dict(rows=rows, exclusions=exclusions), indent=1)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--per-cell", type=int, default=4)
    parser.add_argument("--first", type=int, default=76000000)
    parser.add_argument("--cell", type=int, choices=range(4))
    args = parser.parse_args()
    torch.set_num_threads(1)
    build(
        args.root,
        args.per_cell,
        args.first,
        range(4) if args.cell is None else [args.cell],
    )
