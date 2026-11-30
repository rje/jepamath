"""Cross stock range and shape/scale with and without independently verified partitions."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from scipy.ndimage import binary_erosion
from inventory_static.model import read
from instance_discovery.detect import match
from cross_movie.lesson import net_from
from metric_geometry.score import vectors
from motion_grouping.analyze import describe
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features

VIEWS = ("cylinder", "small_cylinder", "prism", "small_prism")


@torch.inference_mode()
def extract(root, s, cell, quantities=(4, 5, 6)):
    home = root.parent
    folder = root / "scenes" / f"cell-{cell}"
    book = read(folder / "manifest.json")["rows"]
    assert [(r["rank"], r["count"]) for r in book] == [
        (rank, n) for rank in range(48) for n in quantities
    ]
    nets = load_detectors(home, s)
    final = load_head(home / "mask-completion/results", s, "appearance")
    sets = {"detector": [], "reference": []}
    count = []
    visible = []
    for r in book:
        with np.load(folder / f"{r['seed']}.npz") as z:
            imgs = z["frames"]
            truth = z["reference"]
            grid, regs = scene_partitions(imgs, z, nets, final)
            sets["detector"].extend(region_features(grid, regs))
            sets["reference"].extend(region_features(grid, truth))
            count.append(
                [(len(v), match(v, t)) for v, t in zip(regs, truth, strict=True)]
            )
            union = truth.any(1)
            visible.append(
                [(int(f.sum()), int((f & ~binary_erosion(f)).sum())) for f in union]
            )
    raw = {}
    for k, seq in sets.items():
        x = pad_sequence(seq, batch_first=True)
        v = torch.arange(x.shape[1]) < torch.tensor([len(a) for a in seq])[:, None]
        for mode in ("frozen", "paired"):
            path = (
                home / "visible-reservoir/results" / f"plain{s}-side.pt"
                if mode == "frozen"
                else home / "paired-emptying/results" / f"paired-{s}.pt"
            )
            h = net_from(path, "cpu")
            raw[mode + "_" + k] = (
                vectors(h, (x, v)).numpy().reshape(48, len(quantities), 4, 32)
            )
    out = root / "features"
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / f"{s}-{cell}.npz",
        ids=[r["seed"] for r in book],
        counts=np.array(count).reshape(48, len(quantities), 4, 2),
        visible=np.array(visible).reshape(48, len(quantities), 4, 2),
        **raw,
    )


def decisions(a, start, qview, bview):
    # First three axes are the independent camera block, held-out rank and quantity.
    qry = a[:, :, start : start + 2, qview]
    bank = a[:, :, start : start + 2, bview]
    dist = np.square(qry[:, :, :, None, None] - bank[:, None, None, :, :]).sum(-1)
    eye = np.eye(6, dtype=bool)[None, :, None, :, None]
    mean = np.where(eye, 0.0, dist).sum(3) / 5
    diff = mean[..., 1] - mean[..., 0]
    oriented = diff * np.array([1, -1])
    win = (oriented > 0) + 0.5 * (oriented == 0)
    return np.stack((win[:, :, 0], win[:, :, 1], win.prod(2)), axis=-1).mean(1)


def summarize(root):
    rng = np.random.default_rng(330127)
    draw = np.concatenate(
        [rng.integers(i * 8, (i + 1) * 8, (10000, 8)) for i in range(4)], axis=1
    )
    res = {}
    for s in (0, 1):
        files = [np.load(root / "features" / f"{s}-{c}.npz") for c in range(4)]
        counts = np.concatenate([v["counts"] for v in files]).reshape(32, 6, 3, 4, 2)
        n = np.arange(4, 7)[None, None, :, None, None]
        good = (counts == n).all(-1).mean(1)
        detection = {
            str(i + 4): {
                view: describe(good[:, i, j], draw) for j, view in enumerate(VIEWS)
            }
            for i in range(3)
        }
        sources = {
            key: np.concatenate([v[key] for v in files]).reshape(32, 6, 3, 4, 32)
            for key in ("frozen_detector", "paired_detector", "paired_reference")
        }
        cues = np.concatenate([v["visible"] for v in files]).reshape(32, 6, 3, 4, 2)
        sources.update(
            external_tally=counts[..., 0:1],
            area=cues[..., 0:1],
            perimeter=cues[..., 1:2],
        )
        score = {}
        for k, a in sources.items():
            raw = {}
            summary = {}
            for j, view in enumerate(VIEWS):
                for tag, b in (("fixed", 0), ("matched", j)):
                    key = view + "_" + tag
                    raw[key] = [decisions(a, i, j, b) for i in (0, 1)]
                    summary[key] = {
                        str(i + 4): {
                            m: describe(v[:, h], draw)
                            for h, m in enumerate(("lower", "upper", "joint"))
                        }
                        for i, v in enumerate(raw[key])
                    }
            for key, pairs in raw.items():
                summary[key]["range_change"] = describe(
                    pairs[1][:, 2] - pairs[0][:, 2], draw
                )
                for i, p in enumerate(pairs):
                    summary[key][str(i + 4)]["change_from_normal"] = describe(
                        p[:, 2] - raw["cylinder_fixed"][i][:, 2], draw
                    )
            score[k] = summary
        res[s] = dict(detection=detection, comparators=score)
        print(
            s,
            [
                (
                    v,
                    [
                        round(score["paired_detector"][v][str(i)]["joint"][0], 3)
                        for i in (4, 5)
                    ],
                )
                for v in (
                    "cylinder_fixed",
                    "small_cylinder_fixed",
                    "prism_fixed",
                    "small_prism_fixed",
                    "small_prism_matched",
                )
            ],
            flush=True,
        )
        for f in files:
            f.close()
    (root / "summary.json").write_text(
        json.dumps(res, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.seed is None:
        summarize(a.root)
    else:
        extract(a.root, a.seed, a.cell)
