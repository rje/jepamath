"""Keep the upper stock fixed and change only the lower comparison stock."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label, binary_erosion
from inventory_material.exact import render_stocks
from inventory_static.model import read
from motion_grouping.footprints import difference
from paired_emptying.film import initial_geometry


def build(sid, cell, n, z):
    base, xy, r, _ = initial_geometry(sid, cell, n)
    xy = xy - np.asarray(base.scene.box.center)
    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
    imgs = z["frames"]
    blank = z["empty"]
    parts = list(zip(xy, np.repeat(r[:, None], 2, axis=1), strict=True))

    def draw(rows):
        return render_stocks(base, 0.044, rows, "cylinder", posed=True)[0]

    original = draw([parts])[0]
    orig = original.copy()
    orig[~keep] = blank[~keep]
    assert np.array_equal(orig, imgs[0])
    order = np.argsort(r, kind="stable")
    rng = np.random.default_rng([sid, 333159])
    targets = rng.permutation(
        [i for i in range(n) if i not in (order[0], order[n // 2])]
    )
    for target in targets:
        stocks = []
        for removed in (order[0], order[n // 2]):
            remain = [v for j, v in enumerate(parts) if j != removed]
            new_r = np.sqrt(r[target] ** 2 + r[removed] ** 2)
            grow = [
                (pos, np.repeat(new_r, 2) if j == target else dims)
                for j, (pos, dims) in enumerate(parts)
                if j != removed
            ]
            assert np.isclose(sum(dim[0] ** 2 for _, dim in grow), sum(r**2))
            stocks.extend([remain, grow])
        refs = []
        frames = []
        stats = []
        for stock in stocks:
            v = draw([stock] + [stock[:j] + stock[j + 1 :] for j in range(n - 1)])
            m = np.stack([difference(v[0], o) for o in v[1:]])
            fg = difference(blank, v[0]) & keep
            if (
                (m & ~keep).any()
                or m.sum((1, 2)).min() < 8
                or (m.sum(0) > 1).any()
                or not np.array_equal(fg, m.any(0))
                or label(fg, np.ones((3, 3)))[1] != n - 1
            ):
                break
            frame = v[0].copy()
            frame[~keep] = blank[~keep]
            frames.append(frame)
            refs.append(m)
            stats.append([int(fg.sum()), int((fg & ~binary_erosion(fg)).sum())])
        if len(frames) == 4:
            # Prove that an untouched resident did not move or resize.
            if any(
                (ref0 == ref1).all((1, 2)).sum() != n - 2
                for ref0, ref1 in ((refs[0], refs[1]), (refs[2], refs[3]))
            ):
                continue
            fg = z["reference"][0].any(0)
            orig_stats = [int(fg.sum()), int((fg & ~binary_erosion(fg)).sum())]
            return dict(
                frames=frames,
                reference=refs,
                **{k: z[k] for k in ("empty", "ring", "hopper", "box")},
            ), dict(
                target=int(target),
                removed=[int(order[0]), int(order[n // 2])],
                pixels=stats,
                upper_pixels=orig_stats,
                removed_fraction=(r[order[[0, n // 2]]] ** 2 / (r**2).sum()).tolist(),
            )
    return None, None


def render(root, cell):
    src = root.parent / "paired-shape-range/scenes" / f"cell-{cell}"
    dest = root / "edits" / f"cell-{cell}"
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    rejected = Counter()
    for row in read(src / "manifest.json")["rows"]:
        n = row["count"]
        sid = row["seed"]
        if n == 4:
            continue
        with np.load(src / f"{sid}.npz") as z:
            data, meta = build(sid, cell, n, z)
        if data is None:
            rejected[n] += 1
            continue
        np.savez_compressed(dest / f"{sid}.npz", **data)
        rows.append(dict(**row, **meta))
    (dest / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=rejected)) + "\n"
    )
    print(cell, len(rows), rejected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    render(**vars(p.parse_args()))
