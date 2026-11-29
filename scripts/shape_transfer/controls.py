"""Qualify a change of item shape with common weighting across the comparison directions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from jepatrain.placement_eval import intervals
from parent_crosscheck import sha
from site_choice_score import wins
from visible_factorial_balance import balance
from visible_factorial_controls import describe

DIRECTIONS = ((0, 1), (1, 0), (0, 0), (1, 1))


def read_layout(root, row):
    p = root / row["file"]
    if sha(p) != row["sha256"]:
        raise ValueError("Changed display")
    samples = []
    with np.load(p) as z:
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        blank = z["empty"][-1].astype(np.int16)
        for key in ("images", "square_images"):
            blocks = z[key][1:].reshape(40, 4, 128, 128, 3)
            descriptions = []
            for index, frames in enumerate(blocks):
                meta = row["displays"][20 + index]
                if (
                    meta["count"] != 3 + index // 20
                    or meta["max_center_difference_m"] > 0.0005
                ):
                    raise ValueError("Shape pairing changed position or quantity")
                for raw in frames[:-1]:
                    observed = (
                        np.abs(raw.astype(np.int16) - blank).max(-1) > 10
                    ) & keep
                    components, number = label(observed, np.ones((3, 3), bool))
                    sizes = np.bincount(components.ravel(), minlength=number + 1)[1:]
                    if (sizes >= 3).sum() != meta["count"]:
                        raise ValueError("An RGB tubelet frame lost a physical item")
                frame = frames[-1]
                metrics = describe(frame, blank, keep, meta)
                if key == "square_images":
                    metrics["physical_perimeter"] *= 2 / np.sqrt(np.pi)
                mask = (np.abs(frame.astype(np.int16) - blank).max(-1) > 10) & keep
                cc, n = label(mask, np.ones((3, 3), bool))
                areas = np.bincount(cc.ravel(), minlength=n + 1)[1:]
                areas = np.sort(areas[areas >= 3])
                physical = np.sort(np.square(meta["radii_m"]))
                if len(areas) != meta["count"]:
                    raise ValueError("An RGB endpoint lost a physical item")
                metrics["rgb_min_over_remainder"] = areas[0] / (areas.sum() - areas[-1])
                metrics["physical_min_over_remainder"] = physical[0] / (
                    physical.sum() - physical[-1]
                )
                descriptions.append(metrics)
            samples.append(
                {
                    k: np.array([v[k] for v in descriptions]).reshape(2, 4, 5)
                    for k in descriptions[0]
                }
            )
    return samples


def compare(values, seed, individual):
    left, right = values
    query = left[:, :, 0]
    bank = right[:, :, 1:]
    distances = np.abs(query[:, :, None, None, None] - bank[None, None])
    return distance_choices(distances, seed, individual)


def distance_choices(distances, seed, individual):
    if distances.shape != (2, 4, 2, 4, 4):
        raise ValueError("Wrong query and exemplar axes")
    if individual:
        q, a, b = np.indices((4, 4, 4))
        i = (q + a + b + seed) % 4
        j = (q + a + b + seed // 4 + 1) % 4
        gap = distances[:, q, 1, b, j] - distances[:, q, 0, a, i]
    else:
        d = distances.mean(-1)
        gap = d[:, :, 1, None, :] - d[:, :, 0, :, None]
    return wins(gap * np.array([1, -1])[:, None, None, None])


def run(root, expected, out):
    ms = [json.loads((root / f"cell-{c}/manifest.json").read_text()) for c in range(4)]
    rows = [r for m in ms for r in m["rows"]]
    if len(rows) != expected or len({r["seed"] for r in rows}) != expected:
        raise ValueError("Incomplete layout inventory")
    with ProcessPoolExecutor(6) as pool:
        features = list(pool.map(partial(read_layout, root), rows, chunksize=2))
    methods = {}
    for indiv in (False, True) if expected == 16 else (False,):
        by_mode = {}
        for direction in DIRECTIONS:
            stack = {
                k: np.stack(
                    [
                        compare([v[i][k] for i in direction], r["seed"], indiv)
                        for v, r in zip(features, rows, strict=True)
                    ]
                ).reshape(expected, 2, 64)
                for k in features[0][0]
            }
            by_mode[str(direction)] = stack
        results = {}
        for cls in range(2):
            # The two cross-shape directions share the identical comparison weights.
            keys = [
                (str(d), k)
                for d in DIRECTIONS[:2]
                for k in features[0][0]
                if k != "rgb_components"
            ]
            values = np.stack([by_mode[d][k][:, cls] for d, k in keys])
            try:
                w, accuracy = balance(values)
            except ValueError:
                results[str(cls + 3)] = dict(
                    feasible=False,
                    raw_min_share={
                        d: float(v["rgb_min_over_remainder"][:, cls].mean())
                        for d, v in by_mode.items()
                    },
                )
                continue
            results[str(cls + 3)] = dict(
                feasible=True,
                effective=float(np.mean(1 / (w * w).sum(-1))),
                by_direction={
                    d: {k: intervals((x[:, cls] * w).sum(-1)) for k, x in v.items()}
                    for d, v in by_mode.items()
                },
            )
            if expected > 16:
                np.save(out.with_name(f"{out.stem}-{cls}-{int(indiv)}.npy"), w)
        methods["single" if indiv else "mean_four"] = results
    report = dict(
        layouts=expected,
        relevant_displays=80 * expected,
        max_center_difference_m=max(
            v["max_center_difference_m"] for r in rows for v in r["displays"]
        ),
        min_core_pixels=min(v["min_core_pixels"] for r in rows for v in r["displays"]),
        cross_directions=["round to square", "square to round"],
        methods=methods,
    )
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        {
            name: {cls: v["feasible"] for cls, v in d.items()}
            for name, d in methods.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("expected", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.expected, a.out)
