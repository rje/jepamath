"""Calibrate fixed group statistics from occupied fitting pictures and evaluate paired placement outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from dense_motion.evaluate import load
from dense_motion.two_trays import score
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe
from motion_affinity.score import collect


@torch.inference_mode()
def calibrate(root, s):
    trained = root.parent / "background-motion"
    model = load(trained, s, "full_close")
    stats = {}
    handles = []
    count = 0

    def recorder(name):
        def capture(layer, args):
            x = args[0].reshape(args[0].size(0), layer.num_groups, -1).double()
            a = x.mean(2).sum(0)
            b = x.square().mean(2).sum(0)
            if name not in stats:
                stats[name] = [torch.zeros_like(a), torch.zeros_like(b)]
            stats[name][0] += a
            stats[name][1] += b

        return capture

    for name, layer in model.named_modules():
        if isinstance(layer, nn.GroupNorm):
            handles.append(layer.register_forward_pre_hook(recorder(name)))
    for c in range(4):
        with np.load(trained / "upload" / f"{c}.npz") as z:
            ix = z["close"]
            ix = ix[z["label"][ix].any((1, 2))]
            ims = z["im"][ix]
            count += len(ims)
            for batch in torch.from_numpy(ims).split(24):
                model(batch)
    for h in handles:
        h.remove()
    assert count == 2431 - 128
    moments = {
        k: ((a / count).float(), (b / count - (a / count).square()).float())
        for k, (a, b) in stats.items()
    }
    assert all((v > 0).all() for _, v in moments.values()) and len(moments) == 10
    dest = root / "results"
    dest.mkdir(exist_ok=True)
    torch.save(
        dict(weights=model.state_dict(), group_moments=moments), dest / f"fixed-{s}.pt"
    )


def summary(root, arm="fixed"):
    raw = collect(root, "out")
    base = collect(root.parent / "background-motion", "out")
    rd = draws(4, 20, 374119)
    cells = {}
    passes = []
    for s in (0, 1):
        v = raw[f"{s}_{arm}"]
        cell = cells[s] = {}
        for j, p in enumerate(("main", "companion", "split", "blank")):
            cell[p] = {
                k: describe(v[:, j, i], rd)
                for i, k in enumerate(("complete", "tally", "quantity", "bias"))
            }
        occ = v[:, :3, 0].mean(1)
        cell["occupied"] = describe(occ, rd)
        for a in ("window_close", "full_close"):
            cell[a + "_difference"] = describe(
                occ - base[f"{s}_{a}"][:, :3, 0].mean(1), rd
            )
        blank_gain = cell["blank_change"] = describe(
            v[:, 3, 0] - base[f"{s}_full_close"][:, 3, 0], rd
        )
        if arm == "local_close":
            passes.append(
                blank_gain[0] >= 0.10 and blank_gain[1] > 0
                if s == 0
                else blank_gain[1] > -0.05
            )
        gain = cell["window_close_difference"]
        passes.append(
            occ.mean() >= 0.90
            and cell["blank"]["complete"][0] >= 0.90
            and gain[0] >= 0.10
            and gain[1] > 0
            and cell["full_close_difference"][1] > -0.05
        )
    (root / "placement.json").write_text(
        json.dumps(dict(cells=cells, placement_pass=bool(all(passes))), indent=2) + "\n"
    )


def retention_cache(root, c, arm="fixed"):
    from dense_motion import color_count, evaluate
    from inventory_static.model import read

    if arm == "fixed":
        assert read(root / "placement.json")["placement_pass"]
    evaluate.cache(root, c, False, (arm,))
    for full in (False, True):
        color_count.cache(
            root,
            c,
            True,
            arms=(arm,),
            full_frame=full,
            output="full" if full else "window",
        )


def retention(root, arm="fixed"):
    from dense_motion.background_score import colors, geometry
    from inventory_static.model import read, sha

    result = {
        "placement": read(root / "placement.json"),
        "stock": {},
        "color": {},
        "gates": {},
    }
    gates = result["gates"]
    gates["placement"] = result["placement"]["placement_pass"]
    for s in (0, 1):
        g = result["stock"][s] = geometry(root, s, (arm,), arm)
        gates[f"stock_{s}"] = (
            g["gain_thin"][1] > -0.05 and g[arm]["low_stock"][0] > 0.90
        )
        for shape in ("box", "cylinder"):
            q = result["color"][f"{s}_{shape}"] = colors(root, s, shape, (arm,))
            gates[f"paint_{s}_{shape}"] = all(
                q["window"][arm][p]["change"][1] > -0.05 for p in ("object", "both")
            )
    result["qualify"] = all(gates.values())
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["qualify"]:
        files = [
            p
            for s in (0, 1)
            for p in (
                root / "results" / f"{arm}-{s}.pt",
                root.parent / "background-motion/results" / f"window_close-{s}.pt",
            )
        ]
        (root / "held-lock.json").write_text(
            json.dumps(
                {str(p.relative_to(root.parent)): sha(p) for p in files}, indent=2
            )
            + "\n"
        )


def fresh(root, c, arm="fixed"):
    from dense_motion.two_trays import render
    from inventory_static.model import read, sha

    assert read(root / "summary.json")["qualify"]
    assert all(
        sha(root.parent / p) == v for p, v in read(root / "held-lock.json").items()
    )
    render(root / "held", c, stream=375, ranks=8)
    rows = read(root / "held" / f"cell-{c}" / "manifest.json")["rows"]
    assert len(rows) == len({r["seed"] for r in rows}) == 40 and all(
        r["seed"] // 1_000_000 == 375 for r in rows
    )
    score(
        root,
        c,
        source=root / "held",
        studies={arm: root, "window_close": root.parent / "background-motion"},
        prefix="held",
    )


def fresh_summary(root, arm="fixed"):
    from dense_motion.background_score import placements, PLACES

    out = placements(root, True, arm, "window_close")
    gates = {}
    for s, d in out.items():
        g = d["gain"]
        gates[f"gain_{s}"] = g[0] >= 0.10 and g[1] > 0
        for p in PLACES:
            gates[f"{s}_{p}"] = all(
                d[arm][p][k][1] > 0.90 for k in ("complete", "quantity")
            )
    (root / "confirmation.json").write_text(
        json.dumps(
            dict(systems=out, gates=gates, qualify=all(gates.values())), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--cell", type=int)
    p.add_argument("--retention", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--arm", choices=("fixed", "local_close"), default="fixed")
    a = p.parse_args()
    if a.retention:
        if a.cell is None:
            retention(a.root, a.arm)
        else:
            retention_cache(a.root, a.cell, a.arm)
    elif a.fresh:
        if a.cell is None:
            fresh_summary(a.root, a.arm)
        else:
            fresh(a.root, a.cell, a.arm)
    elif a.seed is not None:
        calibrate(a.root, a.seed)
    elif a.cell is not None:
        score(
            a.root,
            a.cell,
            source=a.root.parent / "two-trays",
            studies={a.arm: a.root},
        )
    else:
        summary(a.root, a.arm)
