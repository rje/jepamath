"""Use observed successive removals to locate unsupported regions in the initial stock."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from inventory_static.model import read
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import files, scene_partitions


def footprints(frames):
    settled = frames[::9].astype(np.int16)
    assert len(frames) % 9 == 1
    fg = np.abs(settled - settled[-1]).max(-1) > 10
    assert not np.any(fg[1:] & ~fg[:-1])
    leaving = fg[:-1] & ~fg[1:]
    assert (leaving.sum((1, 2)) >= 8).all()
    assert np.array_equal(leaving.sum(0), fg[0])
    return leaving


@torch.inference_mode()
def run(root, split, cell):
    home = root.parent
    bank = home / "paired-emptying" / split / f"cell-{cell}"
    rows = read(bank / "manifest.json")["rows"]
    nets = [load_detectors(home, s) for s in (0, 1)]
    heads = [
        load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)
    ]
    with np.load(home / "paired-common" / split / f"0-{cell}.npz") as z:
        ids, lengths, owners = z["ids"], z["lengths"][:, 0], z["owners"]
    assert np.array_equal(ids, [row["seed"] for row in rows])
    records = []
    for row, owner, length in zip(rows, owners, lengths, strict=True):
        with np.load(bank / f"{row['seed']}.npz") as z:
            frames = z["frames"]
            truth = footprints(frames)
            _, sets = scene_partitions(frames[:1], z, nets[owner], heads[owner])
        (regions,) = sets
        assert len(regions) == length and len(truth) == row["initial"]
        overlaps = np.count_nonzero(regions[:, None] & truth[None], axis=(2, 3))
        records.append(
            dict(
                seed=row["seed"],
                owner=int(owner),
                event_areas=truth.sum((1, 2)).tolist(),
                proposal_areas=regions.sum((1, 2)).tolist(),
                overlap=overlaps.tolist(),
            )
        )
    dest = root / split
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{cell}.json").write_text(json.dumps(records) + "\n")
    print(split, cell, len(records), flush=True)


@torch.inference_mode()
def edit(root, cell):
    home = root.parent
    bank = [path for c, path, _ in files(home, "edit") if c == cell]
    with np.load(home / "paired-common/edit" / f"0-{cell}.npz") as z:
        ids, lengths, owners = z["ids"], z["lengths"], z["owners"]
    assert np.array_equal(ids, [int(p.stem) for p in bank])
    nets = [load_detectors(home, s) for s in (0, 1)]
    heads = [
        load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)
    ]
    records = []
    for path, owner, expected in zip(bank, owners, lengths, strict=True):
        with np.load(path) as z:
            ims = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            fg = (np.abs(ims.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
            _, regions = scene_partitions(ims, z, nets[owner], heads[owner])
        assert np.array_equal([len(r) for r in regions], expected)
        support = [
            np.any(r & f, (1, 2)).tolist() for r, f in zip(regions, fg, strict=True)
        ]
        records.append(dict(seed=int(path.stem), support=support))
    dest = root / "edit"
    dest.mkdir(exist_ok=True, parents=True)
    (dest / f"{cell}.json").write_text(json.dumps(records) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("fit", "validation", "edit"))
    p.add_argument("cell", type=int)
    a = p.parse_args()
    if a.split == "edit":
        edit(a.root, a.cell)
    else:
        run(**vars(a))
