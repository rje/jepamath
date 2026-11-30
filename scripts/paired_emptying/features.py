"""Cache each trial's initial observed stock with the independently confirmed detector."""

import argparse
from pathlib import Path
import numpy as np
import torch
from inventory_static.model import read
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import visual_sets


def build(root, split, s, cell):
    home = root.parent
    folder = root / split / f"cell-{cell}"
    assert read(root / split / "balance.json")["passed"]
    rows = read(folder / "manifest.json")["rows"]
    nets = load_detectors(home, s)
    final = load_head(home / "mask-completion/results", s, "appearance")
    sets = []
    ids = [r["seed"] for r in rows]
    for sid in ids:
        with np.load(folder / f"{sid}.npz") as z:
            sets.extend(visual_sets(z["frames"][:1], z, nets, final))
    dest = root / "features" / split
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        dest / f"{s}-{cell}.npz",
        features=torch.cat(sets).numpy(),
        lengths=np.array([len(v) for v in sets])[:, None],
        ids=ids,
    )
    print(split, s, cell, len(ids), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("fit", "validation"))
    p.add_argument("s", type=int)
    p.add_argument("cell", type=int)
    build(**vars(p.parse_args()))
