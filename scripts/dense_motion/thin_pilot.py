"""Screen a fixed compact-versus-thin change in a matched motion-video pilot."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from dense_motion.profile_transfer import matched
from instance_discovery.detect import frame_grid
from inventory_static.model import read
from learned_contributions.evaluate import draws
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.footprints import motion_target
from motion_grouping.analyze import describe
from set_comparison.train import region_features


@torch.inference_mode()
def cache(root, c, arm):
    home = root.parent
    frozen = FrozenModels(home)
    dense = [
        load(home / "dense-motion" if arm == "supp" else root, s, arm) for s in (0, 1)
    ]
    units = read(home / "terminal-confirm/screen.json")["units"]
    folder = root / "pilot" / f"cell-{c}"
    data = []
    for row in read(folder / "manifest.json")["rows"]:
        with np.load(folder / f"{row['seed']}.npz") as z:
            clips = [z["compact"], z["thin"]]
            ims = np.stack([v[0, 0] for v in clips])
            truths = [np.stack([motion_target(f) for f in v]) for v in clips]
            results = []
            for s in (0, 1):
                grid = frame_grid(view(ims, "gray"), z, frozen.nets[s][0])
                pieces = [
                    partition(v, window(z))[0]
                    for v in dense[s](torch.from_numpy(ims)).numpy()
                ]
                vec = region_features(grid, pieces)
                x = pad_sequence(vec, batch_first=True)
                valid = (
                    torch.arange(x.shape[1])
                    < torch.tensor([len(v) for v in vec])[:, None]
                )
                vals = frozen.heads[s](x, valid)[:, 0].double().numpy() / units[str(s)]
                frames = []
                for masks, t, val in zip(pieces, truths, vals, strict=True):
                    hit = matched(masks, t)
                    frames.append(
                        [
                            hit[row["focal"]],
                            hit.all() and len(masks) == len(t),
                            abs(val - len(t)) < 0.5,
                        ]
                    )
                results.append(frames)
            data.append(results)
    prefix = "pilot" if arm == "supp" else arm + "-regression"
    np.save(root / f"{prefix}-{c}.npy", np.array(data))


def summarize(root, arm):
    prefix = "pilot" if arm == "supp" else arm + "-regression"
    arr = np.concatenate(
        [np.load(root / f"{prefix}-{c}.npy") for c in range(4)]
    ).astype(float)
    assert arr.shape == (64, 2, 2, 3)
    rd = draws(4, 16, 368119)
    out = {}
    for s in (0, 1):
        d = out[s] = {}
        for j, k in enumerate(("focal", "complete", "quantity")):
            a, b = arr[:, s, :, j].T
            d[k] = dict(
                compact=describe(a, rd),
                thin=describe(b, rd),
                change=describe(b - a, rd),
            )
    qual = False
    for k in ("complete", "focal"):
        a, b = [out[s][k]["change"] for s in (0, 1)]
        qual |= (a[0] <= -0.05 and a[2] < 0 and b[0] <= -0.05 and b[2] < 0) or (
            b[0] <= -0.15 and b[2] < 0 and a[0] <= 0.02
        )
    (root / (prefix + ".json")).write_text(
        json.dumps(dict(systems=out, eligible=bool(qual)), indent=2) + "\n"
    )
    print(qual, [d["focal"] for d in out.values()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    p.add_argument("--arm", choices=("supp", "compact", "thin"), default="supp")
    a = p.parse_args()
    if a.cell is None:
        summarize(a.root, a.arm)
    else:
        cache(a.root, a.cell, a.arm)
