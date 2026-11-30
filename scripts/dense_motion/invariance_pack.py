"""Stage visually predicted stock embeddings and independent motion-region references."""

import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from appearance.frames import view
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from instance_discovery.detect import frame_grid
from inventory_static.model import read
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.footprints import motion_target
from set_comparison.train import region_features


def hidden(ims, z, seed, model, detector=None, regions=None):
    if regions is None:
        keep = window(z)
        regions = [
            partition(x, keep)[0] for x in detector(torch.from_numpy(ims)).numpy()
        ]
    h = model.heads[seed]
    grid = frame_grid(view(ims, "gray"), z, model.nets[seed][0])
    return [
        (h.object_net(v) - h.origin).double().numpy()
        for v in region_features(grid, regions)
    ]


@torch.inference_mode()
def pack(root, c):
    home = root.parent
    model = FrozenModels(home)
    nets = [load(home / "thin-motion", s, "thin") for s in (0, 1)]
    units = read(home / "motion-units/units.json")
    src = home / "fit" / f"cell-{c}"
    rows = read(src / "manifest.json")["rows"]
    data = {}
    ids = [r["seed"] for r in rows]
    assert len(set(ids)) == 64
    for sid in ids:
        with np.load(src / f"{sid}.npz") as z:
            ims = z["frames"].reshape(24, 128, 128, 3)
            for s, h in enumerate(nets):
                e = np.stack([v.sum(0) for v in hidden(ims, z, s, model, h)]).reshape(
                    8, 3, 48
                )
                data.setdefault(f"movies{s}", []).append(e)
    rows = [
        r
        for r in read(home / "motion-affinity/fit" / f"{c}.json")
        if r["style"] in ("rect", "wide")
    ]
    refs = []
    for row in rows:
        path = (
            home / "grouping/fit"
            if row["style"] == "rect"
            else home / "gap-lesson/fit/wide"
        )
        sid = row["seed"]
        with np.load(path / f"cell-{c}" / f"{sid}.npz") as z:
            clips = z["clips"]
            regions = [np.stack([motion_target(clip) for clip in clips])]
            refs.extend([sid] * len(regions[0]))
            for s in (0, 1):
                v = hidden(clips[0, :1], z, s, model, regions=regions)[0]
                data.setdefault(f"ref{s}", []).extend(v)
    for s in (0, 1):
        data[f"prior{s}"] = (
            model.heads[s].proj.weight[0].detach().double().numpy() / units[str(s)]
        )
    dst = root / "upload"
    dst.mkdir(exist_ok=True)
    with np.load(home / "motion-units" / f"fit-{c}.npz") as z:
        assert np.array_equal(refs, z["ids"])
        for s in (0, 1):
            np.testing.assert_allclose(
                np.asarray(data[f"ref{s}"]) @ data[f"prior{s}"],
                z[f"seed{s}"] / units[str(s)],
                atol=1e-6,
            )
    np.savez_compressed(dst / f"{c}.npz", ids=ids, refids=refs, **data)


def lock(root):
    files = sorted((root / "upload").glob("*.npz"))
    assert len(files) == 4
    ids = []
    refs = []
    for p in files:
        with np.load(p) as z:
            ids.extend(z["ids"])
            refs.extend(z["refids"])
            for s in (0, 1):
                assert z[f"movies{s}"].shape == (64, 8, 3, 48)
    assert (
        len(set(ids)) == 256
        and len(refs) == 1792
        and len(set(refs)) == 512
        and not set(ids) & set(refs)
    )
    (root / "fit-lock.json").write_text(
        json.dumps(
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        lock(a.root)
    else:
        pack(a.root, a.cell)
