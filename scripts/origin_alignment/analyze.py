"""Estimate shared-origin effects under both schedules and their layout-paired interaction."""

import argparse
import json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe
from quantity_lesson.analyze import summarize


def contrast(values, draw):
    interval = describe(values["cross"], draw)
    result = dict(cross=interval, gain_pass=interval[0] >= 0.05 and interval[1] > 0)
    if "same_0" in values:
        retention = describe(values["same_0"], draw)
        result.update(ordinary_three_four=retention, retention=retention[1] > -0.05)
    return result


def run(root):
    rng = np.random.default_rng(251927)
    draw = np.concatenate(
        [rng.integers(32 * c, 32 * (c + 1), (10000, 32)) for c in range(4)], axis=1
    )
    report = {}
    for panel, offsets in (("primary", (0, 1, 2)), ("six", (2, 3))):
        ids = [
            [
                r["seed"]
                for m in sorted(
                    (root / panel / "test" / family).glob("cell-*/manifest.json")
                )
                for r in read(m)["rows"]
            ]
            for family in ("dominant", "dispersed")
        ]
        report[panel] = {}
        for seed in (0, 1):
            effects = {}
            systems = {}
            with np.load(root / "results" / f"{panel}-{seed}.npz") as z:
                assert all(
                    np.array_equal(z[k], v)
                    for k, v in zip(("left_ids", "right_ids"), ids, strict=True)
                )
                for k in ("oracle", "tally"):
                    values, systems[k] = summarize(z, offsets, draw, k)
                    if k == "oracle":
                        assert all(np.all(v == 1) for v in values.values())
                for rule in ("normalized", "raw"):
                    deltas = {}
                    for schedule in ("aligned", "decoupled"):
                        arms = {}
                        for target in ("branch", "shared"):
                            for regions in ("detected", "reference"):
                                tag = f"{schedule}-{target}_{rule}_{regions}"
                                vals, systems[tag] = summarize(z, offsets, draw, tag)
                                if regions == "detected":
                                    arms[target] = vals
                        delta = {
                            k: v - arms["branch"][k] for k, v in arms["shared"].items()
                        }
                        deltas[schedule] = delta
                        effects[f"{schedule}_{rule}"] = contrast(delta, draw)
                    interaction = describe(
                        deltas["decoupled"]["cross"] - deltas["aligned"]["cross"], draw
                    )
                    effects[f"interaction_{rule}"] = dict(
                        cross=interaction,
                        attenuation_pass=interaction[0] <= -0.05 and interaction[2] < 0,
                    )
            report[panel][seed] = dict(systems=systems, effects=effects)
            print(panel, seed, effects, flush=True)
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
