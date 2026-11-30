"""Estimate the gain from switching material profiles at fixed endpoint exposure."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from quantity_lesson.analyze import summarize


def run(root):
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
                "steady_detected",
                "switched_detected",
                "steady_reference",
                "switched_reference",
            ):
                vals[k], stats[k] = summarize(z, (0, 1, 2), draw, k)
            assert all(np.all(v == 1) for v in vals["oracle"].values())
            diff = {
                key: describe(vals["switched_detected"][key] - v, draw)
                for key, v in vals["steady_detected"].items()
            }
            out[seed] = dict(
                systems=stats,
                paired_switched_minus_steady=diff,
                benefit=diff["cross"][0] >= 0.05 and diff["cross"][1] > 0,
                retention=diff["same_0"][1] > -0.05,
                absolute=stats["switched_detected"]["all_bounds_pass"],
            )
            print(
                seed,
                [
                    (k, stats[k]["measures"]["cross"])
                    for k in ("steady_detected", "switched_detected", "tally")
                ],
                diff["cross"],
                flush=True,
            )
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
