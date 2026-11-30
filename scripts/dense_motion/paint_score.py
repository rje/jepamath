"""Compare paint augmentation with matched original-paint replays; release new paints only on qualification."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from inventory_static.model import read, sha
from learned_contributions.evaluate import draws
from metric_geometry.score import squared_margin
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes
from motion_affinity.score import collect
from motion_affinity.terminal_confirm import rate
from palette_transfer.render import run as render
from dense_motion.color_count import cache as color_cache
from dense_motion.evaluate import cache as stock_cache

PAINTS = ("original", "object", "tray", "both")
OBJECTS = ((0.78, 0.82, 0.84, 1.0), (0.99, 0.97, 0.22, 1.0))
TRAYS = ((0.28, 0.29, 0.30, 1.0), (0.22, 0.34, 0.995, 1.0))


def held(root, c):
    assert read(root / "summary.json")["qualify"]
    lock = read(root / "held-lock.json")
    assert all(sha(root / "results" / f) == v for f, v in lock.items())
    for shape, stream in (("box", 372), ("cylinder", 373)):
        folder = root / "held-scenes" / shape / f"cell-{c}"
        render(root / "held-scenes", stream * 1000000, c, 32, shape, OBJECTS, TRAYS)
        rr = read(folder / "manifest.json")["rows"]
        assert len(rr) == len({r["seed"] for r in rr}) == 32 and all(
            r["seed"] // 1000000 == stream for r in rr
        )
    color_cache(root, c, True, paint=True, independent=True)


def color_data(root, seed, shape, prefix):
    data = {}
    for c in range(4):
        with np.load(root / f"{prefix}-{seed}-{shape}-{c}.npz") as z:
            for k, v in z.items():
                data.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in data.items()}


def stock(root, s):
    rd = draws(4, 16, 302761)
    td = draws(4, 96, 364911)
    units = read(root.parent / "terminal-confirm/screen.json")["units"][str(s)]
    out = {}
    raw = {}

    def stat(x):
        return describe(x.reshape(64, -1).mean(1), rd)

    for r, arm in (
        (root, "paint"),
        (root, "replay"),
        (root.parent / "thin-motion", "thin"),
    ):
        src = r / "eval" / str(s)
        e, t = [collect(src, k) for k in ("edit", "terminal")]
        v = torch.from_numpy(e[arm + "_scalar"].astype(float))
        m = squared_margin(
            v[:, :6].reshape(128, 2, 3, 1),
            v[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
        ).numpy()
        j = outcomes(m)["both"]
        term = rate(t[arm + "_scalar"] / units)["absolute"]
        raw[arm] = j
        out[arm] = dict(
            joint=stat(j),
            low_stock=describe(term, td),
            complete=stat(e[arm + "_complete"]),
        )
    out["joint_change"] = stat(raw["paint"] - raw["thin"])
    return out


def run(root, independent, *, release=True):
    rd = draws(4, 32, 372913 if independent else 370009)
    out = {}
    rep = []
    retain = []
    absolute = []
    for s in (0, 1):
        for shape in ("box", "cylinder"):
            d = color_data(root, s, shape, "confirm" if independent else "dev")
            if not independent:
                d.update(color_data(root.parent / "count-color", s, shape, "new"))
            result = out[f"{s}_{shape}"] = {}
            for k in ("complete", "quantity", "tally"):
                vals = {}
                for arm in ("thin", "replay", "paint"):
                    if k == "quantity":
                        v = abs(d[arm + "_scalar"] - np.arange(7)) < 0.5
                    elif k == "tally":
                        v = d[arm + "_counts"] == np.arange(7)
                    else:
                        v = d[arm + "_complete"]
                    vals[arm] = v
                for p, paint in enumerate(PAINTS):
                    q = result.setdefault(paint, {})[k] = {}
                    occ = {arm: x[:, p, 1:].mean(1) for arm, x in vals.items()}
                    for arm, v in vals.items():
                        q[arm] = dict(
                            occupied=describe(occ[arm], rd),
                            all_seven=describe(v[:, p].all(1), rd),
                            per_stock=v[:, p].mean(0).tolist(),
                        )
                    for ctrl in ("replay", "thin"):
                        q["gain_" + ctrl] = describe(occ["paint"] - occ[ctrl], rd)
                    if k == "complete" and paint == "object":
                        gain = q["gain_replay"]
                        rep.append(gain[0] >= 0.10 and gain[1] > 0)
                    if k == "complete" and paint in ("original", "tray"):
                        retain.append(q["gain_thin"][1] > -0.05)
                    if k in ("complete", "quantity"):
                        absolute.append(q["paint"]["occupied"][1] > 0.9)
    sc = {} if independent else {s: stock(root, s) for s in (0, 1)}
    ok = all(rep) and (
        independent
        or all(retain)
        and all(
            v["joint_change"][1] > -0.05 and v["paint"]["low_stock"][0] > 0.90
            for v in sc.values()
        )
    )
    result = dict(systems=out, stock=sc, qualify=ok, absolute=all(absolute))
    if not independent and ok and release:
        lock = {f.name: sha(f) for f in (root / "results").glob("*.pt")}
        assert len(lock) == 4
        (root / "held-lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    (root / ("confirmation.json" if independent else "summary.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(ok, result["absolute"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    p.add_argument("--independent", action="store_true")
    a = p.parse_args()
    if a.cell is None:
        run(a.root, a.independent)
    elif a.independent:
        held(a.root, a.cell)
    else:
        stock_cache(a.root, a.cell, False, ("replay", "paint"))
        color_cache(a.root, a.cell, True, paint=True)
