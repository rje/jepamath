"""Paired comparisons for frozen exact-order corrections on the previously fixed panel."""

import argparse
import json
from pathlib import Path
import numpy as np
from order_transfer import ARMS, PANEL_STAMP
from jepatrain.placement_eval import intervals
from parent_crosscheck import sha
from position_direction_results import contrast


def summarize(panel, weights, out, reference):
    if sha(panel) != PANEL_STAMP:
        raise ValueError("panel changed")
    stamp = sha(weights)
    if json.loads((out / "complete.json").read_text()) != dict(stamp=stamp, scenes=96):
        raise ValueError("incomplete")
    seeds = [r["seed"] for r in json.loads(panel.read_text())["rows"]]
    summary, checks = {}, {}
    for parent in ("plain0", "plain1"):
        original = []
        rows = []
        for i in range(0, 96, 8):
            b = json.loads((out / f"{parent}-{i:03}.json").read_text())
            if b["stamp"] != stamp:
                raise ValueError("score identity")
            rows += b["rows"]
        for i in range(0, 96, 16):
            b = json.loads((reference / f"{parent}-{i:03}.json").read_text())
            if b["stamp"] != PANEL_STAMP:
                raise ValueError("reference score identity")
            original += b["rows"]
        if not ([r["seed"] for r in rows] == seeds == [r["seed"] for r in original]):
            raise ValueError("seed order")
        for light in ("lit", "unshadowed"):
            for mode in ("movie", "still", "penultimate", "visible"):
                cmp = {}
                for arm in ARMS if mode != "visible" else ("original",):
                    d = np.array(
                        [
                            r[light][mode][arm] if mode != "visible" else r[light][mode]
                            for r in rows
                        ]
                    )
                    if d.shape != (96, 6, 2) or not np.isfinite(d).all():
                        raise ValueError("invalid distances")
                    if mode == "still" and not np.allclose(
                        d[:, 1], d[:, 2], rtol=0, atol=2e-7
                    ):
                        raise ValueError("shared cutoff mismatch")
                    if mode == "penultimate" and not all(
                        np.allclose(d[:, j], d[:, j + 1], rtol=0, atol=2e-7)
                        for j in (0, 2)
                    ):
                        raise ValueError("shared penultimate mismatch")
                    if arm == "original":
                        ref = np.array([r[light]["100000"][mode] for r in original])
                        delta = np.max(np.abs(ref - d))
                        checks[f"{parent}/{light}/{mode}"] = dict(
                            max_distance_delta=float(delta),
                            changed_outcome_choices=int(
                                np.sum(ref.argmin(-1) != d.argmin(-1))
                            ),
                        )
                    m = d[:, :, 0] - d[:, :, 1]
                    cmp[arm] = contrast(m)
                for arm, base in (
                    ("paired", "original"),
                    ("shuffled", "original"),
                    ("paired", "shuffled"),
                    ("paired_retain", "original"),
                    ("shuffled_retain", "original"),
                    ("paired_retain", "shuffled_retain"),
                    ("paired_retain", "paired"),
                ):
                    if arm in cmp:
                        cmp[arm + "_minus_" + base] = {
                            k: v - cmp[base][k] for k, v in cmp[arm].items()
                        }
                summary[f"{parent}/{light}/{mode}"] = {
                    a: {k: intervals(v) for k, v in ms.items()} for a, ms in cmp.items()
                }
    return dict(conditions=summary, original_reconciliation=checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "weights", "out", "reference"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            summarize(a.panel, a.weights, a.out, a.reference), indent=1, allow_nan=False
        )
    )
