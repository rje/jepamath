"""Score the four matched background/spacing fits and gate the reserved two-tray test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion import color_count, evaluate, two_trays
from dense_motion.paint_score import PAINTS, color_data
from inventory_static.model import read, sha
from learned_contributions.evaluate import draws
from metric_geometry.score import squared_margin
from motion_affinity.score import collect
from motion_affinity.terminal_confirm import rate
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes

ARMS = ("window_wide", "window_close", "full_wide", "full_close")
PRIMARY = "full_close"
CONTROL = "window_close"
PLACES = ("main", "companion", "split", "blank")


def cache(root, c, held):
    if held:
        assert read(root / "summary.json")["qualify"]
        lock = read(root / "held-lock.json")
        assert all(sha(root / "results" / f) == v for f, v in lock.items())
        source = root / "held"
        two_trays.render(source, c, stream=375, ranks=8)
        rows = read(source / f"cell-{c}/manifest.json")["rows"]
        assert len(rows) == len({r["seed"] for r in rows}) == 40
        assert all(r["seed"] // 1_000_000 == 375 for r in rows)
        two_trays.score(
            root,
            c,
            source=source,
            studies={a: root for a in (PRIMARY, CONTROL)},
            prefix="held",
        )
        return
    two_trays.score(
        root, c, source=root.parent / "two-trays", studies={a: root for a in ARMS}
    )
    evaluate.cache(root, c, False, ARMS)
    for full in (False, True):
        color_count.cache(
            root,
            c,
            True,
            arms=ARMS,
            full_frame=full,
            output="full" if full else "window",
        )


def placements(root, held, primary=PRIMARY, control=CONTROL):
    prefix = "held" if held else "out"
    rd = draws(4, 40 if held else 20, 375119 if held else 374119)
    raw = collect(root, prefix)
    out = {}
    for s in (0, 1):
        cell = out[s] = {}
        for a in (*((primary, control) if held else ARMS), "verified"):
            v = raw[f"{s}_{a}"]
            arm = cell[a] = {"occupied": describe(v[:, :3, 0].mean(1), rd)}
            for j, place in enumerate(PLACES):
                arm[place] = {
                    key: describe(v[:, j, i], rd)
                    for i, key in enumerate(("complete", "tally", "quantity", "bias"))
                }
        dif = raw[f"{s}_{primary}"] - raw[f"{s}_{control}"]
        cell["gain"] = describe(dif[:, :3, 0].mean(1), rd)
    return out


def geometry(root, s, arms=ARMS, primary=PRIMARY):
    rd = draws(4, 16, 302761)
    td = draws(4, 96, 364911)
    units = read(root.parent / "terminal-confirm/screen.json")["units"][str(s)]

    def stat(x):
        return describe(x.reshape(64, -1).mean(1), rd)

    joint = {}
    out = {}
    for study, arms in ((root, arms), (root.parent / "thin-motion", ("thin",))):
        src = study / "eval" / str(s)
        e, t = (collect(src, k) for k in ("edit", "terminal"))
        if study == root:
            layout = e["ids"].copy() if "ids" in e else None
        elif layout is not None:
            assert np.array_equal(layout, e["ids"])
        for a in arms:
            v = torch.from_numpy(e[a + "_scalar"].astype(float))
            m = squared_margin(
                v[:, :6].reshape(128, 2, 3, 1),
                v[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
            ).numpy()
            joint[a] = outcomes(m)["both"].astype(float)
            out[a] = dict(
                joint=stat(joint[a]),
                low_stock=describe(rate(t[a + "_scalar"] / units)["absolute"], td),
                complete=stat(e[a + "_complete"]),
            )
    for a in ("thin", "full_wide", CONTROL):
        if a in joint:
            out["gain_" + a] = stat(joint[primary] - joint[a])
    return out


def colors(root, s, shape, arms=ARMS):
    rd = draws(4, 32, 370009)
    prior = color_data(root.parent / "paint-diversity", s, shape, "dev")[
        "paint_complete"
    ][:, :, 1:].mean(2)
    report = {}
    for mode in ("window", "full"):
        d = color_data(root, s, shape, mode)
        arm_results = report[mode] = {}
        for a in arms:
            arm = arm_results[a] = {}
            for i, p in enumerate(PAINTS):
                section = arm[p] = {}
                for k, v in (
                    ("complete", d[a + "_complete"]),
                    ("quantity", abs(d[a + "_scalar"] - np.arange(7)) < 0.5),
                ):
                    x = v[:, i]
                    section[k] = dict(
                        occupied=describe(x[:, 1:].mean(1), rd),
                        per_stock=x.mean(0).tolist(),
                    )
                if mode == "window":
                    section["change"] = describe(
                        d[a + "_complete"][:, i, 1:].mean(1) - prior[:, i], rd
                    )
    return report


def summarize(root, held):
    placement = placements(root, held)
    gates = {}
    result = dict(placement=placement, gates=gates)
    for s, v in placement.items():
        p = v[PRIMARY]
        gates[f"placement_gain_{s}"] = v["gain"][0] >= 0.10 and v["gain"][1] > 0
        gates[f"placement_{s}"] = (
            p["occupied"][0] >= 0.90 and p["blank"]["complete"][0] >= 0.90
        )
        if held:
            gates[f"replicated_{s}"] = all(
                p[q][k][1] > 0.90 for q in PLACES for k in ("complete", "quantity")
            )
    if not held:
        result["geometry"] = {}
        result["color"] = {}
        for s in (0, 1):
            result["geometry"][s] = g = geometry(root, s)
            gates[f"stock_{s}"] = (
                g["gain_thin"][1] > -0.05 and g[PRIMARY]["low_stock"][0] > 0.90
            )
            for shape in ("box", "cylinder"):
                result["color"][f"{s}_{shape}"] = c = colors(root, s, shape)
                gates[f"paint_{s}_{shape}"] = all(
                    c["window"][PRIMARY][p]["change"][1] > -0.05
                    for p in ("object", "both")
                )
    result["qualify"] = all(gates.values())
    if result["qualify"] and not held:
        lock = {f.name: sha(f) for f in (root / "results").glob("*.pt")}
        assert len(lock) == 8
        (root / "held-lock.json").write_text(json.dumps(lock, indent=2))
    (root / ("confirmation.json" if held else "summary.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(gates, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    p.add_argument("--held", action="store_true")
    a = p.parse_args()
    if a.cell is None:
        summarize(a.root, a.held)
    else:
        cache(a.root, a.cell, a.held)
