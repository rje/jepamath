"""Compare focal-instance and whole-scene detection in physically matched shape pairs."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn.utils.rnn import pad_sequence
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from inventory_static.model import read
from learned_contributions.departures import footprints
from learned_contributions.evaluate import draws
from motion_affinity.data import label_map
from motion_affinity.graph import group
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features


def elongation(m):
    y, x = np.where(m)
    coords = np.c_[y - y.mean(), x - x.mean()]
    ev = np.linalg.eigvalsh(coords.T @ coords / len(x) + np.eye(2) / 12)
    return np.sqrt(ev[1] / ev[0])


def matched(ms, truth):
    hit = np.zeros(len(truth), bool)
    if len(ms):
        a = ms.reshape(len(ms), -1).astype(float)
        b = truth.reshape(len(truth), -1).astype(float)
        overlap = a @ b.T
        iou = overlap / (a.sum(1)[:, None] + b.sum(1) - overlap)
        i, j = linear_sum_assignment(-((iou >= 0.5) * (min(iou.shape) + 1) + iou))
        hit[j] = iou[i, j] >= 0.5
    return hit


@torch.inference_mode()
def cache(root, c):
    home = root.parent
    old = FrozenModels(home)
    dense = [load(root, s, "supp") for s in (0, 1)]
    units = read(home / "terminal-confirm/screen.json")["units"]
    folder = home / "shape-order" / f"cell-{c}"
    data = {}
    for row in read(folder / "manifest.json")["rows"]:
        sid = row["seed"]
        n = row["initial"]
        with np.load(folder / f"{sid}.npz") as z:
            ims = []
            truths = []
            for shape in ("cylinder", "box"):
                f = z[shape + "_near"]
                assert np.array_equal(f[0], z[shape + "_far"][0])
                ims.append(f[0])
                truths.append(footprints(f))
            ims = np.stack(ims)
            elong = np.array([[elongation(m) for m in pieces] for pieces in truths])
            focal = elong[1].argmax()
            data.setdefault("elongation", []).append(elong[:, focal])
            for s in (0, 1):
                grid, regs = scene_partitions(ims, z, old.nets[s], old.det[s])
                base = [
                    group(im, label_map(p), {"visual": old.gates[s]["visual"]})[
                        "visual"
                    ]
                    for im, p in zip(ims, regs, strict=True)
                ]
                new = [
                    partition(v, window(z))[0]
                    for v in dense[s](torch.from_numpy(ims)).numpy()
                ]
                for arm, ms in (("old", base), ("dense", new)):
                    vec = region_features(grid, ms)
                    x = pad_sequence(vec, batch_first=True)
                    valid = (
                        torch.arange(x.shape[1])
                        < torch.tensor([len(v) for v in vec])[:, None]
                    )
                    val = old.heads[s](x, valid)[:, 0].double().numpy() / units[str(s)]
                    result = []
                    for t, (p, truth) in enumerate(zip(ms, truths, strict=True)):
                        hit = matched(p, truth)
                        result.append(
                            [
                                hit[focal],
                                hit.all() and len(p) == n,
                                len(p) == n,
                                abs(val[t] - n) < 0.5,
                            ]
                        )
                    data.setdefault(f"{s}_{arm}", []).append(result)
    np.savez_compressed(root / f"profile-{c}.npz", **data)


def run(root):
    data = {}
    for c in range(4):
        with np.load(root / f"profile-{c}.npz") as z:
            for k in z.files:
                data.setdefault(k, []).append(z[k])
    data = {k: np.concatenate(v) for k, v in data.items()}
    elong = data.pop("elongation")
    rd = draws(4, 24, 365921)
    out = {}
    for key, obs in data.items():
        stats = out[key] = {}
        for j, m in enumerate(("focal", "complete", "tally", "quantity")):
            b, r = obs[:, :, j].astype(float).T
            stats[m] = dict(
                cylinder=describe(b, rd),
                rectangle=describe(r, rd),
                change=describe(r - b, rd),
            )
    qualifies = any(
        all(
            out[f"{s}_dense"][k]["change"][0] <= -0.05
            and out[f"{s}_dense"][k]["change"][2] < 0
            for s in (0, 1)
        )
        for k in ("focal", "complete")
    )
    result = dict(
        layouts=len(elong),
        median_elongation=np.median(elong, axis=0).tolist(),
        over_four=(elong > 4).mean(0).tolist(),
        systems=out,
        shape_supplement=qualifies,
    )
    (root / "profile.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        run(a.root)
    else:
        cache(a.root, a.cell)
