"""Verify paired futures before extracting either style's first-frame descriptors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from appearance.frames import view
from instance_discovery.detect import frame_grid
from inventory_static.model import read
from learned_contributions.departures import footprints
from paired_emptying.audit import paired_relation
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features


def audit(root):
    occ = [[], []]
    rows = []
    for c in range(4):
        folder = root / f"cell-{c}"
        book = read(folder / "manifest.json")["rows"]
        assert [(r["rank"], r["initial"]) for r in book] == [
            (i, n) for i in range(8) for n in (2, 3, 4, 5)
        ]
        for r in book:
            rows.append(r)
            with np.load(folder / f"{r['seed']}.npz") as z:
                for i, k in enumerate(("frames", "rect")):
                    f = z[k]
                    m = footprints(f)
                    assert len(m) == r["initial"]
                    visible = (
                        np.abs(f[::9].astype(np.int16) - f[-1]).max(-1) > 10
                    ).any((1, 2))
                    occ[i].append(visible)
    n = np.array([r["initial"] for r in rows])
    expect = n[:, None] == n[None, :]
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        observed = np.array(
            [[paired_relation(x, y) == 0 for y in occ[b]] for x in occ[a]]
        )
        assert np.array_equal(observed, expect)
    asp = np.median([r["aspect"] for r in rows], axis=0)
    data = dict(
        layouts=len(rows),
        attempts=sum(r["attempts"] for r in rows),
        median_max_aspect=asp.tolist(),
        equality_checks=int(4 * len(n) ** 2),
        qualify=bool(len(rows) == 128 and asp[0] < 2 and asp[1] > 3),
    )
    (root / "audit.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data, flush=True)


@torch.inference_mode()
def features(root, cell):
    assert read(root / "audit.json")["qualify"]
    home = root.parent.parent
    folder = root / f"cell-{cell}"
    rows = read(folder / "manifest.json")["rows"]
    nets = [load_detectors(home, s) for s in (0, 1)]
    heads = [
        load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)
    ]
    feats = {(s, k): [] for s in (0, 1) for k in ("detected", "verified")}
    lens = {k: [] for _, k in feats}
    for row in rows:
        owner = (cell + row["rank"]) % 2
        with np.load(folder / f"{row['seed']}.npz") as z:
            fs = [z[k] for k in ("frames", "rect")]
            ims = np.stack([f[0] for f in fs])
            truth = [footprints(f) for f in fs]
            g, regs = scene_partitions(ims, z, nets[owner], heads[owner])
            alt = frame_grid(view(ims, "gray"), z, nets[1 - owner][0])
            for name, parts in [("verified", truth), ("detected", regs)]:
                lens[name].append([len(r) for r in parts])
                for s, grid in ((owner, g), (1 - owner, alt)):
                    feats[s, name].extend(region_features(grid, parts))
    for (s, k), v in feats.items():
        dest = root / k
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest / f"{s}-{cell}.npz",
            ids=[r["seed"] for r in rows],
            lengths=lens[k],
            features=torch.cat(v).numpy(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        audit(a.root)
    else:
        features(a.root, a.cell)
