"""Cache the final two removals, preserving common visual detector ownership across encoders."""

import argparse
from pathlib import Path

import numpy as np
import torch
from appearance.frames import view
from instance_discovery.detect import frame_grid
from inventory_static.model import read
from learned_contributions.departures import footprints
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features


@torch.inference_mode()
def run(root, cell):
    home = root.parent
    path = home / "paired-emptying/validation" / f"cell-{cell}"
    rows = read(path / "manifest.json")["rows"]
    with np.load(home / "paired-common/validation" / f"0-{cell}.npz") as z:
        assert np.array_equal(z["ids"], [r["seed"] for r in rows])
        owners = z["owners"]
    nets = [load_detectors(home, s) for s in (0, 1)]
    heads = [
        load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)
    ]
    feats = {(s, k): [] for s in (0, 1) for k in ("detected", "verified")}
    lens = {k: [] for k in ("detected", "verified")}
    ids = []
    for row, owner in zip(rows, owners, strict=True):
        if row["initial"] <= 2:
            continue
        with np.load(path / f"{row['seed']}.npz") as z:
            frames = z["frames"]
            parts = footprints(frames)
            assert len(parts) == row["initial"] and not np.any(parts[-1] & parts[-2])
            ims = frames[::9][-3:]
            visible = np.abs(ims.astype(np.int16) - ims[-1]).max(-1) > 10
            assert np.array_equal(visible[0], parts[-2:].any(0)) and np.array_equal(
                visible[1], parts[-1]
            )
            truth = [parts[-2:], parts[-1:], parts[:0]]
            grid, regions = scene_partitions(ims, z, nets[owner], heads[owner])
            alt = frame_grid(view(ims, "gray"), z, nets[1 - owner][0])
            ids.append(row["seed"])
            for k, masks in [("detected", regions), ("verified", truth)]:
                lens[k].append([len(r) for r in masks])
                for s, g in ((owner, grid), (1 - owner, alt)):
                    feats[s, k].extend(region_features(g, masks))
    assert len(ids) == 48
    for (s, k), v in feats.items():
        dest = root / k
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest / f"{s}-{cell}.npz",
            ids=ids,
            lengths=lens[k],
            features=torch.cat(v).numpy(),
        )
    print(cell, len(ids), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    run(**vars(p.parse_args()))
