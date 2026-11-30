"""Gate independent two-tray tests on matched surface-color training and retention."""

import argparse
from pathlib import Path
import json
from dense_motion import color_count, evaluate, painted_trays, two_trays
from dense_motion.background_score import colors, geometry
from dense_motion.fixed_norm import (
    fresh as placement_confirm,
    fresh_summary as placement_summary,
)
from inventory_static.model import read, sha
from learned_contributions.evaluate import draws
from motion_affinity.score import collect
from motion_grouping.analyze import describe

ARMS = ("original", "repaint")
METRICS = (
    "complete",
    "missed",
    "extra",
    "blank",
    "quantity",
    "prior_quantity",
    "scalar",
    "blank_count",
)


def cache(root, c, held):
    if held:
        assert read(root / "summary.json")["qualify"]
        assert all(
            sha(root.parent / p) == v for p, v in read(root / "held-lock.json").items()
        )
        src = root / "held-painted"
        painted_trays.render(src, c, ranks=32, stream=381)
        ids = read(src / f"cell-{c}/manifest.json")["ids"]
        assert len(ids) == len(set(ids)) == 32 and all(
            x // 1_000_000 == 381 for x in ids
        )
        painted_trays.score(root, c, src, {a: root for a in ARMS}, "fresh-paint")
        placement_confirm(root, c, "repaint")
        return
    painted_trays.score(
        root, c, root.parent / "painted-trays", {a: root for a in ARMS}, "paint"
    )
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


def summary(root, held):
    if held:
        placement_summary(root, "repaint")
    raw = collect(root, "fresh-paint" if held else "paint")
    rd = draws(4, 32 if held else 16, 381119 if held else 379119)
    gates = {}
    report = dict(painted={}, gates=gates)
    if not held:
        native = collect(root.parent / "painted-trays", "out")
        place = collect(root, "out")
        old_place = collect(root.parent / "background-motion", "out")
        report.update(stock={}, color={}, placement={})
    for s in (0, 1):
        d = report["painted"][s] = {}
        for a in (*ARMS, "verified"):
            v = raw[f"{s}_{a}"]
            d[a] = {
                p: {k: describe(v[:, j, i], rd) for i, k in enumerate(METRICS)}
                for j, p in enumerate(painted_trays.PALETTES)
            }
        a = raw[f"{s}_repaint"][:, :, 0]
        delta = a - raw[f"{s}_original"][:, :, 0]
        d["gain"] = {
            p: describe(delta[:, i], rd) for i, p in enumerate(painted_trays.PALETTES)
        }
        g = d["gain"]["both"]
        gates[f"gain_{s}"] = g[1] > 0 and (held or g[0] >= 0.10)
        if held:
            gates[f"absolute_{s}"] = all(
                d["repaint"][p][k][1] > 0.90
                for p in painted_trays.PALETTES
                for k in ("complete", "quantity")
            )
            continue
        diff = a - native[f"{s}_full_close"][:, :, 0]
        d["against_native"] = {
            p: describe(diff[:, i], rd) for i, p in enumerate(painted_trays.PALETTES)
        }
        gates[f"painted_original_{s}"] = all(
            d["against_native"][p][1] > -0.05 for p in ("original", "object")
        )
        d = report["placement"][s] = {}
        draw = draws(4, 20, 374119)
        for arm in ARMS:
            v = place[f"{s}_{arm}"]
            d[arm] = dict(
                occupied=describe(v[:, :3, 0].mean(1), draw),
                blank=describe(v[:, 3, 0], draw),
                quantity=[describe(x, draw) for x in v[:, :, 2].T],
            )
        diff = (
            place[f"{s}_repaint"][:, :3, 0] - old_place[f"{s}_full_close"][:, :3, 0]
        ).mean(1)
        d["against_native"] = describe(diff, draw)
        gates[f"placement_{s}"] = (
            d["repaint"]["occupied"][0] >= 0.90
            and d["repaint"]["blank"][0] >= 0.90
            and d["against_native"][1] > -0.05
        )
        g = report["stock"][s] = geometry(root, s, ARMS, "repaint")
        gates[f"stock_{s}"] = (
            g["gain_thin"][1] > -0.05 and g["repaint"]["low_stock"][0] > 0.90
        )
        for shape in ("box", "cylinder"):
            q = report["color"][f"{s}_{shape}"] = colors(root, s, shape, ARMS)
            gates[f"color_{s}_{shape}"] = all(
                q["window"]["repaint"][p]["change"][1] > -0.05
                for p in ("object", "both")
            )
    report["qualify"] = all(gates.values())
    (root / ("confirmation-paint.json" if held else "summary.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if not held and report["qualify"]:
        files = [
            p
            for s in (0, 1)
            for p in (
                root / "results" / f"original-{s}.pt",
                root / "results" / f"repaint-{s}.pt",
                root.parent / "background-motion/results" / f"window_close-{s}.pt",
                root.parent / "grounded-fit/results" / f"linear1-supported-{s}.pt",
                root.parent / "conservation-confirm/trace-input" / f"plain{s}-patch.pt",
            )
        ] + [root.parent / "stock-invariance/results/directions.npz"]
        (root / "held-lock.json").write_text(
            json.dumps(
                {str(p.relative_to(root.parent)): sha(p) for p in files}, indent=2
            )
            + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    p.add_argument("--held", action="store_true")
    a = p.parse_args()
    if a.cell is None:
        summary(a.root, a.held)
    else:
        cache(a.root, a.cell, a.held)
