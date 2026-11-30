"""Make the image regions identical across two patch encoders, preserving real detections."""

import argparse
from pathlib import Path

import numpy as np
import torch
from appearance.frames import view
from instance_discovery.detect import frame_grid
from inventory_static.model import read
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import files, scene_partitions
from set_comparison.train import region_features


@torch.inference_mode()
def build(root, split, cell):
    home = root.parent
    study = home / "paired-emptying"
    if split == "edit":
        rows = [f for c, f, _ in files(home, "edit") if c == cell]
        cache = home / "cross-movie/data/edit"
    else:
        folder = study / split / f"cell-{cell}"
        rows = [
            folder / f"{r['seed']}.npz" for r in read(folder / "manifest.json")["rows"]
        ]
        cache = study / "features" / split
    nets = [load_detectors(home, s) for s in (0, 1)]
    heads = [
        load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)
    ]
    baseline = []
    ids = np.array([int(f.stem) for f in rows])
    for s in (0, 1):
        with np.load(cache / f"{s}-{cell}.npz") as z:
            assert np.array_equal(ids.astype(str), z["ids"].astype(str))
            lengths = z["lengths"]
            baseline.append((z["features"], np.r_[0, lengths.sum(1).cumsum()], lengths))
    features = [[], []]
    length = []
    owners = []
    for i, path in enumerate(rows):
        owner = (cell + i // (2 if split == "edit" else 4)) % 2
        owners.append(owner)
        with np.load(path) as z:
            imgs = (
                np.concatenate(
                    [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
                )
                if split == "edit"
                else z["frames"][:1]
            )
            grid, regions = scene_partitions(imgs, z, nets[owner], heads[owner])
            other = frame_grid(view(imgs, "gray"), z, nets[1 - owner][0])
            length.append([len(m) for m in regions])
            original, offsets, old_lengths = baseline[owner]
            assert np.array_equal(length[-1], old_lengths[i])
            for s, g in ((owner, grid), (1 - owner, other)):
                v = torch.cat(region_features(g, regions)).numpy()
                if s == owner:
                    assert np.array_equal(v, original[offsets[i] : offsets[i + 1]])
                features[s].append(v)
    assert owners.count(0) == owners.count(1)
    dest = root / split
    dest.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        np.savez_compressed(
            dest / f"{s}-{cell}.npz",
            ids=ids,
            lengths=length,
            features=np.concatenate(features[s]),
            owners=owners,
        )
    print(cell, split, len(ids), sum(map(sum, length)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("fit", "validation", "edit"))
    p.add_argument("cell", type=int)
    build(**vars(p.parse_args()))
