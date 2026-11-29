"""Audit group location cues that a size change may leave intact."""

from pathlib import Path
import argparse, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import label, center_of_mass
from scipy.spatial.distance import cdist
from site_choice_score import wins
from inventory_static.layout import indices, contrasts

RULES = ("foreground_center", "bounds_center", "component_center", "foreground_spread")


def feature(frame, empty, keep):
    mask = (abs(frame.astype(np.int16) - empty).max(-1) > 10) & keep
    yy, xx = np.nonzero(mask)
    xy = np.column_stack((xx, yy))
    cc, n = label(mask, np.ones((3, 3)))
    counts = np.bincount(cc.ravel())
    keep_ids = np.flatnonzero(counts[1:] >= 3) + 1
    centroids = np.asarray(center_of_mass(mask, cc, keep_ids))[:, ::-1]
    return dict(
        foreground_center=xy.mean(0),
        bounds_center=(xy.min(0) + xy.max(0)) / 2,
        component_center=centroids.mean(0),
        foreground_spread=np.array([xy.std(0).dot(xy.std(0)) ** 0.5]),
    )


def extract(arg):
    p, split = arg
    with np.load(p) as z:
        frames = z["frames"].reshape(-1, 128, 128, 3)
        empty = z["empty"]
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        fs = [feature(f, empty, keep) for f in frames]
    out = {}
    for rule in RULES:
        x = np.stack([f[rule] for f in fs])
        ds = cdist(x, x)
        if split == "test":
            _, b, q = indices()
            d = ds[:, b].mean(-1)
            v = contrasts(d[q]) * np.array([1, -1])[None, :, None, None, None]
            out[rule] = wins(v[3]).reshape(2, 64)
        else:
            ij = np.arange(8) * 3
            byarm = {}
            for k, arm in [(1, "movement"), (2, "resizing")]:
                gap = ds[ij[:, None], ij[None] + k]
                hits = wins(gap - np.diag(gap)[:, None])
                c = np.arange(8) // 4
                byarm[arm] = [
                    hits[~np.eye(8, dtype=bool)].mean(),
                    hits[(c[:, None] == c) & ~np.eye(8, dtype=bool)].mean(),
                    hits[c[:, None] != c].mean(),
                ]
            out[rule] = byarm
    return out


def run(root):
    out = {}
    winner = None
    for split in ("pilot", "fit", "test"):
        items = []
        for c in range(4):
            d = root / split / f"cell-{c}"
            for r in json.loads((d / "manifest.json").read_text())["rows"]:
                items.append((d / (str(r["seed"]) + ".npz"), split))
        with ProcessPoolExecutor(6) as pool:
            records = list(pool.map(extract, items, chunksize=4))
        if split == "test":
            a = np.load(root / "test-controls.npz")
            assert a["seeds"].tolist() == [int(p.stem) for p, _ in items]
            w = a["weights"]
            res = {
                k: (np.stack([t[k] for t in records]) * w).sum(-1).mean(0).tolist()
                for k in RULES
            }
        else:
            res = {
                k: {
                    arm: np.asarray([t[k][arm] for t in records]).mean(0).tolist()
                    for arm in ("resizing", "movement")
                }
                for k in RULES
            }
            if split == "pilot":
                winner = max(RULES, key=lambda k: res[k]["resizing"][1])
        out[split] = res
        print(split, winner, res[winner], flush=True)
    (root / "geometry.json").write_text(
        json.dumps(
            dict(
                metrics=out,
                selected=winner,
                training_order=["all", "same-count", "different-count"],
                test_order=["three", "four"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
