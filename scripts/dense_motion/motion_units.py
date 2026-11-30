"""Re-estimate the readout scale on distinct ordinary detector-fitting movies."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from appearance.frames import view
from instance_discovery.detect import frame_grid
from inventory_static.model import read
from learned_contributions.evaluate import draws
from motion_affinity.score import collect
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from motion_grouping.footprints import motion_target
from set_comparison.train import region_features


@torch.inference_mode()
def cache(root, c):
    home = root.parent
    model = FrozenModels(home)
    rows = [
        r
        for r in read(home / "motion-affinity/fit" / f"{c}.json")
        if r["style"] in ("rect", "wide")
    ]
    assert len(rows) == len({r["seed"] for r in rows}) == 128
    data = {}
    ids = []
    for row in rows:
        rect = row["style"] == "rect"
        folder = home / "grouping/fit" if rect else home / "gap-lesson/fit/wide"
        sid = row["seed"]
        with np.load(folder / f"cell-{c}" / f"{sid}.npz") as z:
            clips = z["clips"]
            masks = np.stack([motion_target(clip) for clip in clips])
            im = clips[0, :1]
            assert np.all(clips[:, 0] == im[0]) and not (masks.sum(0) > 1).any()
            ids.extend([sid] * len(masks))
            for s in (0, 1):
                grid = frame_grid(view(im, "gray"), z, model.nets[s][0])
                h = model.heads[s]
                v = region_features(grid, [masks])[0]
                u = h.proj(h.object_net(v) - h.origin)[:, 0].double().numpy()
                data.setdefault(f"seed{s}", []).extend(u)
    np.savez_compressed(root / f"fit-{c}.npz", ids=ids, **data)


def effects(old, new, rd):
    old = old.astype(float)
    new = new.astype(float)
    return dict(
        previous=describe(old, rd),
        candidate=describe(new, rd),
        change=describe(new - old, rd),
    )


def summary(root):
    home = root.parent
    old_units = read(home / "terminal-confirm/screen.json")["units"]
    data = collect(root, "fit")
    assert np.unique(data["ids"]).size == 512
    fit = {str(s): float(data[f"seed{s}"].mean()) for s in (0, 1)}
    (root / "units.json").write_text(json.dumps(fit, indent=2) + "\n")
    result = {}
    gates = {}
    rd = draws(4, 32, 376119)
    geom = draws(4, 16, 356001)
    small = draws(4, 96, 364911)
    for s in (0, 1):
        old = old_units[str(s)]
        scale = old / fit[str(s)]
        cell = result[s] = dict(
            old_unit=old,
            motion_unit=fit[str(s)],
            region_count=len(data["ids"]),
            scale=scale,
        )
        for paint, study in (("orange", "stock-range"), ("green", "stock-range-green")):
            found = np.concatenate(
                [
                    np.load(home / study / f"result-{c}.npz")[f"{s}_found"]
                    for c in range(4)
                ]
            )
            stock = np.arange(10)
            a = abs(found - stock) < 0.5
            b = abs(found * scale - stock) < 0.5
            d = cell[paint] = [effects(a[:, n], b[:, n], rd) for n in range(10)]
            gates[f"{s}_{paint}"] = (
                d[9]["change"][0] >= 0.10
                and d[9]["change"][1] > 0
                and all(q["candidate"][1] > 0.90 for q in d[-3:])
            )
        with np.load(home / "thin-motion/confirmation" / f"raw-{s}.npz") as z:
            v = z["new"][:, :6].reshape(-1, 3) / old
        a, b = [
            (abs(v * k - [5, 5, 6]) < 0.5).all(1).reshape(64, -1).mean(1)
            for k in (1, scale)
        ]
        cell["five_six"] = effects(a, b, geom)
        v = collect(home / "thin-motion/eval" / str(s), "terminal")["thin_scalar"] / old
        a, b = [(abs(v * k - [2, 1, 0]) < 0.5).all(1) for k in (1, scale)]
        cell["two_one_zero"] = effects(a, b, small)
        gates[f"{s}_retention"] = all(
            cell[k]["change"][1] > -0.05 for k in ("five_six", "two_one_zero")
        )
    (root / "summary.json").write_text(
        json.dumps(
            dict(systems=result, gates=gates, qualify=all(gates.values())), indent=2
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
