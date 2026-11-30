"""Predeclared contrasts in the same frozen reference banks with paired layout intervals."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe
from quantity_lesson.analyze import summarize


def run(root, six):
    rng = np.random.default_rng(249387)
    draw = np.concatenate(
        [rng.integers(32 * c, 32 * (c + 1), (10000, 32)) for c in range(4)], axis=1
    )
    result = {}
    for name, offsets, src in (("primary", (0, 1, 2), root), ("six", (2, 3), six)):
        result[name] = {}
        ids = [
            [
                v["seed"]
                for m in sorted((src / "test" / k).glob("cell-*/manifest.json"))
                for v in read(m)["rows"]
            ]
            for k in ("dominant", "dispersed")
        ]
        for seed in (0, 1):
            with np.load(root / "results" / f"{name}-{seed}.npz") as z:
                assert all(
                    np.array_equal(z[k], v)
                    for k, v in zip(("left_ids", "right_ids"), ids)
                )
                labels = ["tally", "oracle"] + [
                    f"{arm}_{rule}_{kind}"
                    for arm in ("varied", "branch", "shared", "initial", "shuffled")
                    for rule in ("normalized", "raw")
                    for kind in ("detected", "reference")
                ]
                vals = {}
                systems = {}
                for k in labels:
                    vals[k], systems[k] = summarize(z, offsets, draw, k)
                assert all(np.all(v == 1) for v in vals["oracle"].values())
                pairs = {
                    "embedding_length": ("varied_raw", "varied_normalized"),
                    "shared_origin": ("shared_normalized", "branch_normalized"),
                    "raw_training_vs_initial": ("varied_raw", "initial_raw"),
                    "raw_training_vs_shuffle": ("varied_raw", "shuffled_raw"),
                    "shared_length_secondary": ("shared_raw", "shared_normalized"),
                    "raw_shared_vs_branch": ("shared_raw", "branch_raw"),
                }
                effects = {}
                for key, (new, old) in pairs.items():
                    delta = {
                        m: describe(vals[new + "_detected"][m] - v, draw)
                        for m, v in vals[old + "_detected"].items()
                    }
                    gain = delta["cross"]
                    effects[key] = dict(
                        contrast=delta,
                        gain_pass=gain[0] >= 0.05 and gain[1] > 0,
                        absolute=systems[new + "_detected"]["all_bounds_pass"],
                    )
                    if name == "primary":
                        effects[key]["retention"] = delta["same_0"][1] > -0.05
                result[name][seed] = dict(systems=systems, effects=effects)
                print(
                    name,
                    seed,
                    {
                        k: effects[k]["contrast"]["cross"]
                        for k in ("shared_origin", "embedding_length")
                    },
                    flush=True,
                )
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "six"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
