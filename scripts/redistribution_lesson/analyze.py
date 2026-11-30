"""Estimate the gain from switching material profiles at fixed endpoint exposure."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from quantity_lesson.analyze import summarize


def run(root, lesson="redistribution_lesson"):
    control, treatment = (
        ("branch", "shared") if lesson == "shared_origin" else ("steady", "switched")
    )
    rng = np.random.default_rng(235830)
    draw = np.concatenate(
        [rng.integers(32 * c, 32 * (c + 1), (10000, 32)) for c in range(4)], axis=1
    )
    out = {}
    ids = [
        [
            r["seed"]
            for m in sorted((root / "test" / k).glob("cell-*/manifest.json"))
            for r in read(m)["rows"]
        ]
        for k in ("dominant", "dispersed")
    ]
    assert all(
        sha(root / "results" / n) == h
        for n, h in read(root / "results/weights.json").items()
    )
    for seed in range(2):
        with np.load(root / "results" / f"primary-{seed}.npz") as z:
            assert all(
                np.array_equal(z[k], v) for k, v in zip(("left_ids", "right_ids"), ids)
            )
            vals = {}
            stats = {}
            for k in (
                "oracle",
                "tally",
                control + "_detected",
                treatment + "_detected",
                control + "_reference",
                treatment + "_reference",
            ):
                vals[k], stats[k] = summarize(z, (0, 1, 2), draw, k)
            assert all(np.all(v == 1) for v in vals["oracle"].values())
            diff = {
                key: describe(vals[treatment + "_detected"][key] - v, draw)
                for key, v in vals[control + "_detected"].items()
            }
            out[seed] = dict(
                systems=stats,
                **{"paired_" + treatment + "_minus_" + control: diff},
                benefit=diff["cross"][0] >= 0.05 and diff["cross"][1] > 0,
                retention=diff["same_0"][1] > -0.05,
                absolute=stats[treatment + "_detected"]["all_bounds_pass"],
            )
            print(
                seed,
                [
                    (k, stats[k]["measures"]["cross"])
                    for k in (control + "_detected", treatment + "_detected", "tally")
                ],
                diff["cross"],
                flush=True,
            )
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--lesson",
        choices=("redistribution_lesson", "shared_origin"),
        default="redistribution_lesson",
    )
    run(**vars(p.parse_args()))
