"""Evaluate quantity directions through the locked detector, support and endpoint contracts."""

import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
from dense_motion.evaluate import examples, load
from dense_motion.invariance_pack import hidden
from inventory_static.model import read
from learned_contributions.evaluate import draws
from metric_geometry.score import squared_margin
from motion_affinity.score import collect
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes

ARMS = ("prior", "move", "resize")


@torch.inference_mode()
def cache(root, c):
    home = root.parent
    mod = FrozenModels(home)
    det = [load(home / "thin-motion", s, "thin") for s in (0, 1)]
    data = {}

    def encode(key, ims, z, regions=None):
        for s in (0, 1):
            vals = hidden(ims, z, s, mod, det[s], regions)
            data.setdefault(f"{key}{s}", []).append(np.stack([v.sum(0) for v in vals]))

    af = home / "single-factors" / f"cell-{c}"
    for sid in read(af / "manifest.json")["ids"]:
        with np.load(af / f"{sid}.npz") as z:
            encode("factors", z["ims"], z, [x[None] for x in z["masks"]])
    for p, study in (("orange", "stock-range"), ("green", "stock-range-green")):
        src = home / study / f"cell-{c}"
        for r in read(src / "manifest.json")["rows"]:
            with np.load(src / f"{r['seed']}.npz") as z:
                encode(p, z["ims"], z)
                encode(
                    p + "_verified", z["ims"], z, [z["masks"][:n] for n in range(10)]
                )
    inp = home / "thin-motion/confirmation/inputs"
    rr = [r for r in sorted(read(inp / "rows.json")) if r[0] == c]
    assert len(rr) == 32
    for *_, sid in rr:
        with np.load(inp / f"{sid}.npz") as z:
            encode(
                "five",
                np.concatenate(
                    [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
                ),
                z,
            )
    for sid, _, ims, z, _ in examples(home, c, "terminal"):
        encode("terminal", ims, z)
    np.savez_compressed(root / f"features-{c}.npz", **data)


def summary(root):
    home = root.parent
    features = collect(root, "features")
    rs = draws(4, 16, 378119)
    rr = draws(4, 32, 376119)
    rg = draws(4, 16, 356001)
    rt = draws(4, 96, 364911)
    units = read(home / "motion-units/units.json")
    arms = {}
    gates = {}
    with np.load(root / "results/directions.npz") as weights:
        for s in (0, 1):
            aggregates = {}
            for arm in ARMS:
                stats = arms.setdefault(s, {})[arm] = {}
                w = weights[f"{arm}{s}"]
                v = {k[:-1]: x @ w for k, x in features.items() if k.endswith(str(s))}
                x = v["factors"].reshape(64, 2, 2, 2, 4)
                size = abs(np.diff(x, axis=3)).reshape(64, -1).mean(1)
                position = (
                    np.stack(
                        [
                            abs(x[..., j] - x[..., i])
                            for i, j in combinations(range(4), 2)
                        ],
                        -1,
                    )
                    .reshape(64, -1)
                    .mean(1)
                )
                stats["size"] = describe(size, rs)
                stats["position"] = describe(position, rs)
                for paint in ("orange", "green", "orange_verified", "green_verified"):
                    y = v[paint]
                    accuracy = abs(y - np.arange(10)) < 0.5
                    inc = abs(np.diff(y) - 1) < 0.5
                    stats[paint] = dict(
                        accuracy=[describe(z, rr) for z in accuracy.T],
                        increment=[describe(z, rr) for z in inc.T],
                    )
                    if arm == "resize" and "verified" not in paint:
                        gates[f"{s}_{paint}"] = all(
                            z[1] > 0.90
                            for k in ("accuracy", "increment")
                            for z in stats[paint][k][-3:]
                        )
                five = v["five"]
                if arm == "prior":
                    with np.load(
                        home / "thin-motion/confirmation" / f"raw-{s}.npz"
                    ) as z:
                        np.testing.assert_allclose(
                            five, z["new"] / units[str(s)], atol=1e-5
                        )
                    for p, study in (
                        ("orange", "stock-range"),
                        ("green", "stock-range-green"),
                    ):
                        expect = np.concatenate(
                            [
                                np.load(home / study / f"result-{c}.npz")[f"{s}_found"]
                                for c in range(4)
                            ]
                        )
                        scale = (
                            read(home / "terminal-confirm/screen.json")["units"][str(s)]
                            / units[str(s)]
                        )
                        np.testing.assert_allclose(v[p], expect * scale, atol=1e-5)
                direct = (
                    (abs(five[:, :6].reshape(-1, 3) - [5, 5, 6]) < 0.5)
                    .all(1)
                    .reshape(64, -1)
                    .mean(1)
                )
                ref = torch.from_numpy(five)
                m = squared_margin(
                    ref[:, :6].reshape(128, 2, 3, 1),
                    ref[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
                ).numpy()
                joint = outcomes(m)["both"].reshape(64, -1).mean(1)
                small = (abs(v["terminal"] - [2, 1, 0]) < 0.5).all(1).astype(float)
                stats.update(
                    direct=describe(direct, rg),
                    joint=describe(joint, rg),
                    small=describe(small, rt),
                )
                aggregates[arm] = dict(
                    size=size,
                    position=position,
                    direct=direct,
                    joint=joint,
                    small=small,
                )
            comparison = arms[s]["comparisons"] = {}
            for ctrl in ("prior", "move"):
                d = describe(
                    aggregates[ctrl]["size"] - aggregates["resize"]["size"], rs
                )
                comparison["size_improvement_" + ctrl] = d
                gates[f"{s}_size_{ctrl}"] = d[0] >= 0.01 and d[1] > 0
            d = comparison["position_increase"] = describe(
                aggregates["resize"]["position"] - aggregates["prior"]["position"], rs
            )
            gates[f"{s}_position"] = d[2] < 0.02
            for k, draw in (("direct", rg), ("joint", rg), ("small", rt)):
                d = comparison["change_" + k] = describe(
                    aggregates["resize"][k] - aggregates["prior"][k], draw
                )
                gates[f"{s}_{k}"] = d[1] > -0.05
    (root / "summary.json").write_text(
        json.dumps(
            dict(systems=arms, gates=gates, qualify=all(gates.values())), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summary(a.root)
    else:
        cache(a.root, a.cell)
