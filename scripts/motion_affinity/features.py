"""Sample local pixel-pair features with original and deliberately split labels on fixed images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from inventory_static.model import read
from motion_grouping.render import motion_target
from motion_affinity.data import edges, label_map
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions


def bisect(source):
    out = source.copy()
    if not out.any():
        return out
    label = 1 + np.bincount(out.ravel())[1:].argmax()
    y, x = np.where(out == label)
    axis = x if np.ptp(x) >= np.ptp(y) else y
    take = axis > np.median(axis)
    if take.any():
        out[y[take], x[take]] = int(out.max()) + 1
    assert np.array_equal(source != 0, out != 0)
    return out


def edge_inputs(im, pred, truth):
    smooth = (
        uniform_filter(im.astype(np.float32), size=(3, 3, 1), mode="nearest")
        .round()
        .astype(np.uint8)
    )
    for coords, same, diff, source_same in edges(pred, truth):
        ay, ax, by, bx = coords
        ys = np.stack(
            [
                np.rint(ay + (by - ay) * alpha).astype(int)
                for alpha in (0, 0.25, 0.5, 0.75, 1)
            ],
            axis=1,
        )
        xs = np.stack(
            [
                np.rint(ax + (bx - ax) * alpha).astype(int)
                for alpha in (0, 0.25, 0.5, 0.75, 1)
            ],
            axis=1,
        )
        direct = im[ys, xs].reshape(len(ay), 15)
        sm = smooth[ys[:, ::2], xs[:, ::2]].reshape(len(ay), 9)
        dif = np.abs(
            direct[:, :3].astype(np.int16) - direct[:, -3:].astype(np.int16)
        ).astype(np.uint8)
        geo = np.column_stack(
            [
                source_same * 255,
                (by - ay) * 28 + 128,
                (bx - ax) * 28 + 128,
                (pred[ys, xs] > 0) * 255,
            ]
        ).astype(np.uint8)
        features = np.column_stack([direct, sm, dif, geo])
        cat = np.where(same, 0, np.where(diff, 1, 2)).astype(np.uint8)
        yield coords, features, cat


@torch.inference_mode()
def collect(root, cell):
    home = root.parent
    assert read(root / "audit.json")["qualify"]
    nets = [load_detectors(home, s) for s in (0, 1)]
    heads = [
        load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)
    ]
    data = {s: {j: [] for j in range(3)} for s in (0, 1)}
    synthetic = [0, 0]
    for r in read(root / "fit" / f"{cell}.json"):
        k = r["style"]
        sid = r["seed"]
        bank = home / "grouping/fit" if k == "rect" else home / "gap-lesson/fit" / k
        with np.load(bank / f"cell-{cell}" / f"{sid}.npz") as z:
            clips = z["clips"]
            im = clips[0, 0]
            truth = label_map(np.stack([motion_target(f) for f in clips]))
            for s in (0, 1):
                _, (parts,) = scene_partitions(im[None], z, nets[s], heads[s])
                orig = label_map(parts)
                rng = np.random.default_rng(
                    [356012, sid, s, ("rect", "wide", "narrow").index(k)]
                )
                for j, pred in enumerate((orig, bisect(orig))):
                    blocks = list(edge_inputs(im, pred, truth))
                    x = np.concatenate([b[1] for b in blocks])
                    cat = np.concatenate([b[2] for b in blocks])
                    if j and ((cat == 0) & (x[:, 27] == 0)).any():
                        synthetic[s] += 1
                    for group in range(3):
                        ix = np.flatnonzero(cat == group)
                        if len(ix) > 96:
                            ix = rng.choice(ix, 96, replace=False)
                        data[s][group].append(x[ix])
    out = root / "upload"
    out.mkdir(exist_ok=True)
    for s, d in data.items():
        np.savez_compressed(
            out / f"{s}-{cell}.npz", **{str(k): np.concatenate(v) for k, v in d.items()}
        )
    print(cell, synthetic, flush=True)


def finish(root):
    paths = sorted((root / "upload").glob("*.npz"))
    assert len(paths) == 8
    book = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (root / "fit-lock.json").write_text(json.dumps(book, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        finish(a.root)
    else:
        collect(a.root, a.cell)
