"""Pair exactly the same branch images with aligned or partly decoupled origin foils."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.ndimage import label
from inventory_static.model import read
from shared_origin.audit import grouping


def schedule(steps, seed, layouts):
    rng = np.random.default_rng(seed)
    shape = (steps, 16)
    # Each quartet becomes two two-stock trials, with all four endpoints exposed in both arms.
    cells = rng.integers(layouts, size=shape)
    sibling = rng.random(shape) < 3 / 7
    flip = rng.integers(2, size=shape)
    swap_low = rng.integers(2, size=shape)
    swap_high = rng.integers(2, size=shape)
    order = np.stack((swap_low, 1 - swap_low, 2 + swap_high, 3 - swap_high), axis=-1)
    branch = rng.integers(4, size=(*shape, 4))
    other = (branch + rng.integers(1, 4, size=(*shape, 4))) % 4
    stock = order * 4 + branch
    # Use one low and one high origin for sibling trials, each with two different branches.
    siblings = np.stack(
        (
            stock[..., 0],
            order[..., 0] * 4 + other[..., 0],
            stock[..., 2],
            order[..., 2] * 4 + other[..., 2],
        ),
        -1,
    )
    across = stock[..., [0, 2, 1, 3]]
    aligned = np.where(sibling[..., None], siblings, across)
    decoupled = np.where(((~sibling) & (flip == 1))[..., None], stock, aligned)
    return (
        cells,
        aligned.reshape(*shape, 2, 2),
        decoupled.reshape(*shape, 2, 2),
        sibling,
    )


def audit(root):
    books = [read(f)["rows"] for f in sorted(root.glob("cell-*/manifest.json"))]
    rows = [r for book in books for r in book]
    assert len(books) == 4 and len({len(book) for book in books}) == 1
    counts = Counter()
    cores = []
    area_choices, center_choices = [], []
    for c, book in enumerate(books):
        for r in book:
            n = np.array([s["count"] for s in r["stocks"]])
            counts.update(n.tolist())
            with np.load(root / f"cell-{c}" / f"{r['seed']}.npz") as z:
                groups = grouping(z["frames"][:, 0])
                assert z["frames"].shape == (16, 3, 128, 128, 3)
                assert np.array_equal(
                    groups[:, None] == groups[None],
                    np.arange(16)[:, None] // 4 == np.arange(16)[None] // 4,
                )
                assert (
                    len(
                        {
                            im.tobytes()
                            for im in z["frames"][:, 1:].reshape(-1, 128, 128, 3)
                        }
                    )
                    == 32
                )
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                masks = (
                    abs(z["frames"][:, 1:].astype(np.int16) - z["empty"]).max(-1) > 10
                ) & keep
                areas = masks.sum(axis=(-2, -1))
                for pair, expected_count in zip(masks, n, strict=True):
                    for plane in pair:
                        cc, _ = label(plane, np.ones((3, 3)))
                        assert (
                            np.count_nonzero(np.bincount(cc.ravel())[1:] >= 3)
                            == expected_count
                        )
                coords = np.indices(keep.shape)
                centers = np.stack(
                    [(masks * axis).sum(axis=(-2, -1)) / areas for axis in coords], -1
                )
                for values, target in (
                    (areas[..., None], area_choices),
                    (centers, center_choices),
                ):
                    distance = cdist(values[:, 0], values[:, 1])
                    margin = distance - distance.diagonal()[:, None]
                    target.append((margin > 0) + 0.5 * (margin == 0))
            assert (
                len(np.unique(n[:8])) == len(np.unique(n[8:])) == 1 and n[8] == n[0] + 1
            )
            cores.extend(s["core"] for s in r["stocks"])
    lay, a, d, sib = schedule(10000, 250927, len(rows))
    assert np.array_equal(
        np.sort(a.reshape(-1, 4), axis=1), np.sort(d.reshape(-1, 4), axis=1)
    )
    results = {}
    for name, idx in [("aligned", a), ("decoupled", d)]:
        i, j = idx[..., 0], idx[..., 1]
        same = i // 4 == j // 4
        eq = i // 8 == j // 8
        assert np.all(i != j) and np.all(same == sib[..., None])
        results[name] = dict(
            shared_initial_picture=float(same.mean()),
            different_origin_same_quantity=float(((~same) & eq).sum() / (~same).sum()),
        )
        for key, tables in (("area", area_choices), ("center", center_choices)):
            table = np.asarray(tables)
            choices = (table[lay[..., None], i, j] + table[lay[..., None], j, i]) / 2
            results[name][f"{key}_branch_choice"] = float(choices.mean())
    assert (
        not results["aligned"]["different_origin_same_quantity"]
        and 0.49 < results["decoupled"]["different_origin_same_quantity"] < 0.51
    )
    result = dict(
        layouts=len(rows),
        stock_counts=dict(counts),
        cue_pass=all(
            0.45 <= v[k] <= 0.55
            for v in results.values()
            for k in ("area_branch_choice", "center_branch_choice")
        ),
        min_core=min(cores),
        trials=lay.size * 2,
        identical_image_multisets=True,
        schedules=results,
    )
    (root / "schedule-audit.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    audit(**vars(p.parse_args()))
