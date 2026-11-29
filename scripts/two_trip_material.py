"""Cross both loads with cuboid area at fixed footprint diagonal on identical two-trip development layouts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from empty_claw_foreground import foreground_area
from ending_calibration_items import Ineligible
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Template, load_yaml
from two_trip_development import render_layout


def render_family(seed, start, spec, limiter, thin_axis=None):
    reach = np.random.default_rng([seed, 861]).uniform(0.044, 0.050)
    # 2xy / (x²+y²) specifies area at fixed diagonal. The three footprints
    # contain 1x, 2x or 2.56x the small object's area at identical height.
    angles = (
        np.arcsin(
            np.array([0.36, 0.72, 0.9216] if thin_axis is None else [0.22, 0.44, 0.96])
        )
        / 2
    )
    shapes = [(float(reach * np.cos(a)), float(reach * np.sin(a))) for a in angles]
    scenes = [
        render_layout(
            seed, start, spec, limiter, payload_box=shape, thin_axis=thin_axis
        )
        for shape in shapes
    ]
    reference = scenes[0][0]
    hopper = reference["hopper"]
    queries, areas = [], []
    max_trace = 0.0
    for scene, _ in scenes:
        q = scene["queries"]
        if not np.array_equal(scene["hopper"], hopper) or not np.array_equal(
            scene["ring"], reference["ring"]
        ):
            raise ValueError("Changed camera mask")
        max_trace = max(
            max_trace,
            float(
                np.linalg.norm(
                    scene["claw_trace"] - reference["claw_trace"], axis=1
                ).max()
            ),
        )
        if ((q[0] != reference["queries"][0]).any(-1) & ~hopper).any():
            raise Ineligible("changing ungrasped shapes changed the masked empty movie")
        if ((q[:, 48:51] != reference["queries"][:1, 48:51]).any(-1) & ~hopper).any():
            raise Ineligible("masked final frame discloses scale or outcome")
        four = q.reshape(2, 2, 56, 128, 128, 3)
        areas.append(
            np.stack(
                [
                    foreground_area(four, hopper, t, r).reshape(4)
                    for t, r in ((16, 7), (38, 29))
                ],
                axis=-1,
            )
        )
        queries.append(q)
    if max_trace > 1e-5:
        raise Ineligible("claw path changed between shapes")
    # The raw measurements are CPU stimulus diagnostics, kept outside the RGB bank.
    return dict(queries=np.stack(queries), hopper=hopper, ring=reference["ring"]), dict(
        seed=seed,
        starting_count=start,
        half_extents_xy_m=shapes,
        half_height_m=0.022 if thin_axis is None else 0.007,
        thin_axis=thin_axis,
        count_by_history=scenes[0][1]["final_counts"],
        max_matched_path_distance_m=max_trace,
        foreground_areas=np.asarray(areas).tolist(),
        min_carry_pixels=min(row["min_payload_pixels"] for _, row in scenes),
        min_reveal_pixels=min(row["min_revealed_pixels"] for _, row in scenes),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--per-cell", type=int, default=4)
    p.add_argument("--cell", type=int, choices=range(4), required=True)
    p.add_argument("--thin", action="store_true")
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    limiter = RenderLimiter(str(a.root.parent / ".limiter"), 60)
    t = load_yaml("configs/v4b_small.yaml", Template)
    side, start = ("left", "right")[a.cell % 2], 1 + a.cell // 2
    spec = t.model_copy(
        update={"scene": t.scene.model_copy(update={"hopper_sides": (side,)})}
    )
    rows, excluded = [], Counter()
    for i in range(30 * a.per_cell):
        seed = (89000000 if a.thin else 88000000) + 10000 * a.cell + i
        try:
            bank, row = render_family(
                seed, start, spec, limiter, len(rows) % 2 if a.thin else None
            )
        except Ineligible as e:
            excluded[str(e)] += 1
            if i < 4:
                print(seed, str(e), flush=True)
            continue
        f = a.root / f"{seed}.npz"
        np.savez_compressed(f, **bank)
        rows.append(
            dict(**row, cell=a.cell, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        )
        if len(rows) == a.per_cell:
            break
    if len(rows) != a.per_cell:
        raise ValueError(f"Cell {a.cell} supplied {len(rows)} layouts: {excluded}")
    (a.root / "manifest.json").write_text(
        json.dumps(dict(rows=rows, exclusions=excluded), indent=2)
    )
