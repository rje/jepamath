"""Derive local object-affinity labels from recorded single-object motion, then audit support."""

import argparse, json
from pathlib import Path

import numpy as np
import torch
from inventory_static.model import read
from motion_grouping.render import motion_target
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions


DIRECTIONS = tuple(
    (dy * n, dx * n) for n in (1, 2, 4) for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1))
)


def label_map(regions):
    # Zero denotes background. Resolve any overlaps by the first detector region.
    out = np.zeros(regions.shape[1:], np.int16)
    for i in range(len(regions) - 1, -1, -1):
        out[regions[i]] = i + 1
    return out


def edges(pred, truth):
    y, x = np.where(pred != 0)
    h, w = pred.shape
    for dy, dx in DIRECTIONS:
        yy = y + dy
        xx = x + dx
        ok = (yy >= 0) & (xx >= 0) & (yy < h) & (xx < w)
        ay, ax, by, bx = y[ok], x[ok], yy[ok], xx[ok]
        use = pred[by, bx] != 0
        ay, ax, by, bx = ay[use], ax[use], by[use], bx[use]
        ta, tb = truth[ay, ax], truth[by, bx]
        same = (ta == tb) & (ta > 0)
        different = (ta != tb) & (ta > 0) & (tb > 0)
        owner_same = pred[ay, ax] == pred[by, bx]
        yield (ay, ax, by, bx), same, different, owner_same


@torch.inference_mode()
def audit(root, split, cell):
    home = root.parent
    rect = home / "grouping" / ("fit" if split == "fit" else "dev")
    cyl = home / "gap-lesson" / ("fit" if split == "fit" else "pilot")
    nets = [load_detectors(home, s) for s in (0, 1)]
    heads = [
        load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)
    ]
    rows = []
    for style, bank in [
        ("rect", rect),
        ("wide", cyl / "wide"),
        ("narrow", cyl / "narrow"),
    ]:
        folder = bank / f"cell-{cell}"
        for row in read(folder / "manifest.json")["rows"]:
            sid = row["seed"]
            with np.load(folder / f"{sid}.npz") as z:
                clips = z["clips"]
                im = clips[0, 0]
                assert (clips[:, 0] == im).all()
                moving = np.stack([motion_target(clip) for clip in clips])
                assert (moving.sum(0) <= 1).all()
                ref = z["reference"]
                iou = (moving & ref).sum((1, 2)) / (moving | ref).sum((1, 2))
                if not (iou >= 0.98).all():
                    continue
                truth = label_map(moving)
                systems = []
                for s in (0, 1):
                    _, (pieces,) = scene_partitions(im[None], z, nets[s], heads[s])
                    pred = label_map(pieces)
                    count = np.zeros(5, int)
                    for _, same, diff, link in edges(pred, truth):
                        count += [
                            same.sum(),
                            diff.sum(),
                            (~(same | diff)).sum(),
                            (diff & link).sum(),
                            (same & ~link).sum(),
                        ]
                    systems.append(count.tolist())
            rows.append(
                dict(seed=sid, style=style, min_iou=float(iou.min()), systems=systems)
            )
    dest = root / split
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{cell}.json").write_text(json.dumps(rows) + "\n")


def summarize(root):
    summary = {}
    ids = {}
    for split in ("fit", "held"):
        rows = [r for c in range(4) for r in read(root / split / f"{c}.json")]
        ids[split] = {r["seed"] for r in rows}
        groups = {
            k: [r for r in rows if k == "all" or r["style"] == k]
            for k in ("all", "rect", "wide", "narrow")
        }
        summary[split] = {}
        for s in (0, 1):
            summary[split][s] = {}
            for k, rs in groups.items():
                count = np.array([r["systems"][s] for r in rs])
                summary[split][s][k] = dict(
                    parents=len({r["seed"] for r in rs}),
                    images=len(rs),
                    links=count.sum(0).tolist(),
                    contributing_parents=[
                        len({r["seed"] for r in rs if r["systems"][s][j]})
                        for j in range(5)
                    ],
                )
    assert not ids["fit"] & ids["held"]
    out = dict(
        splits=summary,
        qualify=all(
            summary[split][s]["all"]["contributing_parents"][1] >= min_n
            for split, min_n in [("fit", 32), ("held", 8)]
            for s in (0, 1)
        ),
    )
    (root / "audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        out["qualify"],
        [
            (k, [v[s]["all"]["contributing_parents"] for s in (0, 1)])
            for k, v in summary.items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--split", choices=("fit", "held"))
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.split is None:
        summarize(a.root)
    else:
        audit(a.root, a.split, a.cell)
