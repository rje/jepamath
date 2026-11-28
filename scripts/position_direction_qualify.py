"""Verify the position-direction inputs and report prespecified visible movement controls."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from collections import Counter

import numpy as np


def score_pixels(z, light):
    q, box, hopper = [z[f"{light}_{k}"] for k in ("queries", "box", "hopper")]
    assert q.shape == (6, 36, 128, 128, 3)
    assert np.array_equal(q[0, :20], q[1, :20]) and np.array_equal(q[2, :20], q[3, :20])
    assert np.array_equal(q[1, 20], q[2, 20])
    for k in (0, 1):
        assert np.array_equal(q[2 * k, 19], q[2 * k + 1, 19])
    extent = np.argwhere(box.repeat(8, 0).repeat(8, 1))
    axis = np.sign(extent[:, 1].mean() - np.argwhere(hopper)[:, 1].mean())
    roi = (np.indices(hopper.shape)[0] < extent[:, 0].min()) & ~hopper
    x = []
    for route in q:
        xy = []
        for idx in (19, 20):
            changed = (abs(route[idx].astype(float) - route[0]).max(-1) > 10) & roi
            xy.append(axis * np.nonzero(changed)[1].mean() if changed.any() else np.nan)
        x.append(xy)
    return np.array(x)


def wins(z):
    return np.where(np.isfinite(z), (np.sign(z) + 1) / 2, 0.5)


def summarize(r):
    allrows = []
    rejects = Counter()
    records = {l: [] for l in ("lit", "unshadowed")}
    for c in range(4):
        manifest = json.loads(
            (r / "scenes" / f"cell-{c}" / "manifest.json").read_text()
        )
        assert len(manifest["rows"]) == 24
        rejects.update(manifest["rejects"])
        for row in manifest["rows"]:
            assert (
                row["start"] == 1 + c // 2 and row["hopper"] == ("left", "right")[c % 2]
            )
            seed = row["seed"]
            assert 55000000 + 10000 * c <= seed < 55000000 + 10000 * c + 240
            allrows.append(seed)
            p = r / "scenes" / row["file"]
            assert sha256(p.read_bytes()).hexdigest() == row["sha256"]
            with np.load(p) as z:
                for l, v in records.items():
                    v.append(score_pixels(z, l))
    assert len(set(allrows)) == len(allrows) == 96
    checked = []
    for d in (
        "direction-pair",
        "layout-scale-s0",
        "layout-scale-s1",
        "parent-crosscheck",
    ):
        original = json.loads((r.parent / d / "payload" / "manifest.json").read_text())[
            "rows"
        ]
        assert not set(allrows) & {row["seed"] for row in original}
        checked.append(d)
    stats = {}
    for l, rows in records.items():
        a = np.stack(rows)
        motion = a[:, :, 1] - a[:, :, 0]
        # Same penultimate image for each equal-location comparison, identical cutoff for the diagonal.
        metrics = {}
        for label, s in (
            ("x_change", motion),
            ("penultimate_x", a[:, :, 0]),
            ("cutoff_x", a[:, :, 1]),
        ):
            metrics[label] = {
                name: float(wins(s[:, i] - s[:, j]).mean())
                for name, i, j in (
                    ("near_hopper_add_over_return", 1, 0),
                    ("near_box_add_over_return", 3, 2),
                    ("common_cutoff_add_over_return", 1, 2),
                    ("ordinary_add_over_return", 5, 4),
                )
            }
        metrics["factorial_motion_sign_accuracy"] = float(
            wins(motion[:, :4] * [-1, 1, -1, 1]).mean()
        )
        metrics["factorial_missing_motion_scores"] = int(
            (~np.isfinite(motion[:, :4])).sum()
        )
        assert (
            min(
                metrics["x_change"][k]
                for k in (
                    "near_hopper_add_over_return",
                    "near_box_add_over_return",
                    "common_cutoff_add_over_return",
                )
            )
            > 0.75
        ), metrics
        stats[l] = metrics
    return dict(
        layouts=96,
        lighting_conditions=2,
        routes_per_layout=6,
        verified_lit_and_unshadowed_routes=96 * 6 * 2,
        identical_penultimate_history_pairs_per_light=192,
        identical_diagonal_cutoff_pairs_per_light=96,
        rejected=dict(rejects),
        disjoint_from=checked,
        pixel=stats,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    data = summarize(a.root)
    tmp = a.root / "qualification.tmp"
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(a.root / "qualification.json")
    print(json.dumps(data, indent=1))
