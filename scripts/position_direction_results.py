"""Paired conditional position and motion contrasts for a crossed six-route panel."""

import argparse
import json
from pathlib import Path

import numpy as np
from direction_pair_results import wins
from jepatrain.placement_eval import intervals
from parent_crosscheck import sha


ROUTES = (
    "hopper_return",
    "hopper_in",
    "box_return",
    "box_in",
    "straight_return",
    "straight_in",
)
MODES = ("visible", "movie", "still", "penultimate")
STAGES = ("untouched", "5000", "30000", "100000")


def contrast(m):
    """Each vector is calculated before aggregating over layouts."""
    directions = m[:, [1, 3, 5]] - m[:, [0, 2, 4]]
    position = m[:, [2, 3]] - m[:, [0, 1]]
    diagonal = m[:, 1] - m[:, 2]
    out = {}
    for n, k in enumerate(("hopper", "box", "straight")):
        out[f"{k}_dir_margin"] = directions[:, n]
        out[f"{k}_dir_order"] = wins(directions[:, n])
    for n, k in enumerate(("return", "in")):
        out[f"{k}_position_margin"] = position[:, n]
        out[f"{k}_box_side_order"] = wins(position[:, n])
    for i, name in enumerate(ROUTES):
        out[f"{name}_margin"] = m[:, i]
        out[f"{name}_accuracy"] = wins(m[:, i] if i % 2 else -m[:, i])
    out.update(
        direction=directions[:, :2].mean(1),
        direction_order=wins(directions[:, :2]).mean(1),
        position=position.mean(1),
        position_order=wins(position).mean(1),
        diagonal_margin=diagonal,
        diagonal_order=wins(diagonal),
        straight_minus_cross_order=wins(directions[:, 2])
        - wins(directions[:, :2]).mean(1),
        straight_minus_cross_margin=directions[:, 2] - directions[:, :2].mean(1),
        crossed_balanced=((wins(m[:, [1, 3]]) + wins(-m[:, [0, 2]])) / 2).mean(1),
        straight_balanced=(wins(m[:, 5]) + wins(-m[:, 4])) / 2,
    )
    return out


def summary(manifest_path, results):
    stamp = sha(manifest_path)
    rows = json.loads(manifest_path.read_text())["rows"]
    n = len(rows)
    assert n == 96 and len({r["seed"] for r in rows}) == n
    assert json.loads((results / "complete.json").read_text()) == dict(
        stamp=stamp, rows=n
    )
    summary_rows = {}
    decisions = {}
    for arm in ("plain0", "plain1"):
        scores = []
        for begin in range(0, n, 16):
            block = json.loads((results / f"{arm}-{begin:03}.json").read_text())
            assert block["stamp"] == stamp and len(block["rows"]) == 16
            scores += block["rows"]
        assert [s["seed"] for s in scores] == [r["seed"] for r in rows]
        for light in ("lit", "unshadowed"):
            for stage in STAGES:
                margins = {}
                for mode in MODES:
                    d = np.array([s[light][stage][mode] for s in scores])
                    assert d.shape == (n, 6, 2) and np.isfinite(d).all()
                    if mode == "still":
                        assert np.allclose(d[:, 1], d[:, 2], atol=2e-7, rtol=0), np.abs(
                            d[:, 1] - d[:, 2]
                        ).max()
                    if mode == "penultimate":
                        for ret, add in ((0, 1), (2, 3)):
                            assert np.allclose(d[:, ret], d[:, add], atol=2e-7, rtol=0)
                    margins[mode] = d[:, :, 0] - d[:, :, 1]
                values = {mode: contrast(m) for mode, m in margins.items()}
                for mode in ("still", "penultimate"):
                    values[f"movie_minus_{mode}"] = {
                        k: v - values[mode][k] for k, v in values["movie"].items()
                    }
                dst = summary_rows[f"{arm}/{light}/{stage}"] = {
                    mode: {k: intervals(v) for k, v in ms.items()}
                    for mode, ms in values.items()
                }
                if stage == "100000":
                    decisions[f"{arm}/{light}"] = dict(
                        reveal=min(dst["visible"][r + "_accuracy"][1] for r in ROUTES)
                        > 0.75,
                        history=dst["movie_minus_still"]["direction"][1] > 0,
                        direction=all(
                            dst["movie"][k][1] > 0.60
                            for k in (
                                "hopper_dir_order",
                                "box_dir_order",
                                "diagonal_order",
                            )
                        ),
                    )
    return dict(conditions=summary_rows, criteria=decisions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    print(json.dumps(summary(a.manifest, a.results), allow_nan=False, indent=1))
