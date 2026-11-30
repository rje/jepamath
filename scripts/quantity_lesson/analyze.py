"""Paired interval estimates of retention, curriculum benefit and held-out six transfer."""

import argparse
import json
from pathlib import Path

import numpy as np

from inventory_static.model import read
from motion_grouping.analyze import describe


def summarize(z, offsets, draw, key):
    metrics = {}
    cross = []
    directional = {}
    for a in offsets:
        for b in offsets:
            if abs(a - b) > 1:
                continue
            m = z[f"{key}_{a}_{b}"]
            assert m.shape == (128, 2, 5, 2) and np.isfinite(m).all()
            if a == b:
                aligned = m * np.array([1, -1])
                hits = (aligned > 0) + 0.5 * (aligned == 0)
                metrics[f"same_{a}"] = hits.mean((1, 2, 3))
            else:
                role = int(b > a)
                truth = 3 + a + role
                aligned = m[..., role] * (2 * role - 1)
                scores = ((aligned > 0) + 0.5 * (aligned == 0)).mean(2)
                directional[f"{truth}_query{a}_bank{b}"] = [
                    describe(scores[:, i], draw) for i in range(2)
                ]
                cross.append(scores.mean(1))
    metrics["cross"] = np.mean(cross, 0)
    return metrics, dict(
        measures={k: describe(v, draw) for k, v in metrics.items()},
        directions=directional,
        all_bounds_pass=all(
            v[1] > 0.75 for directions in directional.values() for v in directions
        ),
    )


def run(root, six):
    rng = np.random.default_rng(225830)
    draw = np.concatenate(
        [rng.integers(32 * c, 32 * (c + 1), (10000, 32)) for c in range(4)], axis=1
    )
    result = {}
    for name, offsets, scenes in (("primary", (0, 1, 2), root), ("six", (2, 3), six)):
        result[name] = {}
        ids = [
            [
                r["seed"]
                for m in sorted((scenes / "test" / k).glob("cell-*/manifest.json"))
                for r in read(m)["rows"]
            ]
            for k in ("dominant", "dispersed")
        ]
        for seed in (0, 1):
            with np.load(root / "scores" / f"{name}-{seed}.npz") as z:
                assert all(
                    np.array_equal(z[key], expected)
                    for key, expected in zip(("left_ids", "right_ids"), ids)
                )
                measures = {}
                models = {}
                for label in (
                    "oracle",
                    "tally",
                    "narrow_detected",
                    "varied_detected",
                    "narrow_reference",
                    "varied_reference",
                ):
                    measures[label], models[label] = summarize(z, offsets, draw, label)
                assert all(np.all(v == 1) for v in measures["oracle"].values())
                delta = {
                    k: describe(measures["varied_detected"][k] - baseline, draw)
                    for k, baseline in measures["narrow_detected"].items()
                }
                gain = delta["cross"]
                report = dict(
                    models=models,
                    varied_minus_narrow=delta,
                    benefit=gain[0] >= 0.05 and gain[1] > 0,
                )
                if name == "primary":
                    report["retention"] = delta["same_0"][1] >= -0.05
                result[name][seed] = report
                print(
                    name,
                    seed,
                    {k: models[k]["measures"]["cross"][0] for k in models},
                    delta["cross"],
                    flush=True,
                )
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "six"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
