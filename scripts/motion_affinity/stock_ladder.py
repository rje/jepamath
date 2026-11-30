"""Trace unrestricted absolute stock estimates on each settled frame in five-start movies."""

import argparse
import json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from learned_contributions.departures import footprints
from learned_contributions.evaluate import draws
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe


def cache(root, c):
    models = FrozenModels(root.parent)
    folder = root / f"cell-{c}"
    data = {}
    for i, r in enumerate(read(folder / "manifest.json")["rows"]):
        if r["initial"] != 5:
            continue
        with np.load(folder / f"{r['seed']}.npz") as z:
            frames = z["frames"]
            masks = footprints(frames)
            assert len(masks) == 5
            v = models.encode(
                frames[::9], z, (c + i // 4) % 2, [masks[j:] for j in range(6)]
            )
        for k in ("0_visual", "1_visual", "tally_visual", "complete_visual"):
            data.setdefault(k, []).append(v[k])
    assert len(data["tally_visual"]) == 16
    np.savez_compressed(root / f"out-{c}.npz", **data)


def run(root):
    arrays = {}
    for c in range(4):
        with np.load(root / f"out-{c}.npz") as z:
            for k in z.files:
                arrays.setdefault(k, []).append(z[k])
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    truth = np.arange(5, -1, -1)
    t = arrays["tally_visual"]
    complete = arrays["complete_visual"].astype(bool)
    metrics = dict(
        complete=complete,
        tally=t == truth,
        under=t < truth,
        over=t > truth,
        wrong_masks_at_correct_tally=(t == truth) & ~complete,
    )
    units = read(root.parent / "terminal-confirm/screen.json")["units"]
    for s, unit in units.items():
        metrics[f"encoder_{s}"] = np.abs(arrays[f"{s}_visual"] / unit - truth) < 0.5
    rd = draws(4, 16, 366911)
    out = {}
    for k, v in metrics.items():
        high = v[:, :3].mean(1)
        low = v[:, 3:].mean(1)
        out[k] = dict(
            by_stock={str(n): describe(v[:, j], rd) for j, n in enumerate(truth)},
            high_minus_low=describe(high - low, rd),
        )
    (root / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        run(a.root)
    else:
        cache(a.root, a.cell)
