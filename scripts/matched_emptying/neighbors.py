"""Construct physically matched far and near rectangular stocks and observe each removal."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from cylinder_spacing.render import geometry
from inventory_material.exact import render_stocks
from inventory_static.render import Reject, box_tokens, hopper_px
from learned_contributions.departures import footprints
from matched_emptying.replay import movie
from palette_transfer.components import masks


def neighbor_gap(parts):
    trees = [cKDTree(np.argwhere(m)) for m in parts]
    return min(
        (float(trees[i].query(trees[j].data)[0].min()), i, j)
        for i in range(len(parts))
        for j in range(i)
    )


def make(sid, cell, n):
    base, far, near, radius, _ = geometry(sid, cell, n)
    rng = np.random.default_rng([sid, 355159])
    asp = np.exp(rng.uniform(-1, 1, n))
    dims = (
        0.5
        * np.sqrt(np.pi)
        * radius[:, None]
        * np.stack((np.sqrt(asp), 1 / np.sqrt(asp)), 1)
    )
    box = box_tokens(base)
    hp, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hp
    parts = [list(zip(q, dims, strict=True)) for q in (far, near)]
    blank, fi, ni = render_stocks(base, 0.018, [[], *parts])[0]
    masks2 = [
        masks((np.abs(im.astype(np.int16) - blank).max(-1) > 10) & keep, False)
        for im in (fi, ni)
    ]
    if any(len(m) != n for m in masks2):
        raise Reject("unresolved objects")
    fg, ng = [neighbor_gap(m) for m in masks2]
    if not (fg[0] >= 5 and 2 <= ng[0] <= 3):
        raise Reject("gap qualification")
    same = (masks2[0][:, None] == masks2[1][None]).all((2, 3))
    if same.sum() != n - 1:
        raise Reject("stationary object shifted")
    moving = np.flatnonzero(~same.any(0))
    if len(moving) != 1 or moving[0] not in ng[1:]:
        raise Reject("wrong near pair")
    films = []
    for q, im, ref in zip((far, near), (fi, ni), masks2, strict=True):
        spec = dict(xy_m=q, half_extents_m=np.c_[dims, np.full(n, 0.009)])
        f = movie(base, spec, im, keep, blank)
        obs = footprints(f)
        if not ((obs[:, None] == ref[None]).all((2, 3)).sum() == n):
            raise Reject("departure disagreement")
        films.append(f)
    return dict(
        far=films[0], near=films[1], empty=blank, box=box, hopper=hp, ring=ring
    ), [fg[0], ng[0]]


def run(root, cell, bank, per_count):
    dest = root / f"cell-{cell}"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    bad = Counter()
    for rank in range(per_count):
        for n in range(2, 6):
            for j in range(250):
                sid = (
                    bank * 1000000
                    + cell * 200000
                    + 500 * (4 * rank + n - 2)
                    + 2 * j
                    + (rank + n) % 2
                )
                try:
                    arrays, g = make(sid, cell, n)
                except Reject as e:
                    bad[str(e)] += 1
                    continue
                np.savez_compressed(dest / f"{sid}.npz", **arrays)
                rows.append(dict(seed=sid, n=n, rank=rank, gaps=g))
                break
            else:
                raise RuntimeError((cell, rank, n, bad))
    (dest / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=bad)) + "\n"
    )
    print(cell, len(rows), bad, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("cell", "bank", "per_count"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
