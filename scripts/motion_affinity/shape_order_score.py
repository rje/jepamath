"""Score single frames in the four matched profile and departure conditions."""

import argparse
import json
from pathlib import Path

import numpy as np

from inventory_static.model import read
from learned_contributions.departures import footprints
from learned_contributions.evaluate import draws
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe

CONDITIONS = ("cylinder_near", "cylinder_far", "box_near", "box_far")


def cache(root, cell):
    home = root.parent
    data = {}
    m = FrozenModels(home)
    folder = root / f"cell-{cell}"
    rows = read(folder / "manifest.json")["rows"]
    assert len(rows) == 24
    for row in rows:
        own = (cell + row["rank"]) % 2
        with np.load(folder / f"{row['seed']}.npz") as z:
            for k in CONDITIONS:
                frames = z[k]
                f = footprints(frames)
                result = m.encode(frames[::9][-3:], z, own, [f[-2:], f[-1:], f[:0]])
                for a in ("0_visual", "1_visual", "tally_visual", "complete_visual"):
                    data.setdefault(k + "_" + a, []).append(result[a])
    np.savez_compressed(root / f"out-{cell}.npz", **data)


def run(root):
    cal = read(root.parent / "terminal-confirm/screen.json")["units"]
    rd = draws(4, 24, 365911)
    pred = {}
    data = {}
    for c in range(4):
        with np.load(root / f"out-{c}.npz") as z:
            for k in z.files:
                data.setdefault(k, []).append(z[k])
    for seed in ("0", "1", "tally"):
        scores = {}
        base = None
        for cond in CONDITIONS:
            v = np.concatenate(data[f"{cond}_{seed}_visual"]) / cal.get(seed, 1)
            classes = np.array([2, 1, 0])
            d = (v[:, :, None] - classes) ** 2
            near = d == d.min(-1, keepdims=True)
            p = near[:, np.arange(3), np.arange(3)] / near.sum(-1)
            joint = p.prod(1)
            if base is None:
                base = joint
            scores[cond] = dict(
                sequence=describe(joint, rd),
                states=p.mean(0).tolist(),
                paired=describe(joint - base, rd),
            )
        pred[seed] = scores
    ok = all(
        pred[s][k]["sequence"][0] >= 0.9 and pred[s][k]["paired"][1] > -0.10
        for s in ("0", "1")
        for k in CONDITIONS
    )
    (root / "summary.json").write_text(
        json.dumps(dict(systems=pred, promising=ok), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        run(a.root)
    else:
        cache(a.root, a.cell)
