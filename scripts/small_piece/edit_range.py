"""Measure the supply of separated moving pieces in the geometry of the missed additions."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from geometry_lesson.render import shoot, Reject


def run(root, cell):
    base = 281000000 + cell * 10000
    folders = [root / arm / f"cell-{cell}" for arm in ("ordinary", "small")]
    for folder in folders:
        folder.mkdir(exist_ok=True, parents=True)
    rows = []
    rejects = Counter()
    covered = set()
    feasible = Counter()
    for offset in range(80):
        seed = base + offset
        n = 2 + offset % 4
        try:
            c, t, meta = shoot(
                seed, cell, n, False, False, shrink=True, shrink_range=(0.0028, 0.007)
            )
            j = meta["focal"]
            ca, ta = (int(item[0]["reference"][j].sum()) for item in (c, t))
            gap = t[1]["measures"][j]["nearest_px"]
            feasible[str(ta)] += 1
            if ca < 50 or ta < 11 or ta > 19:
                raise Reject("projected focal area")
            if not 2 <= gap <= 9:
                raise Reject("starting gap")
            key = (n, ta <= 14)
            if key in covered:
                raise Reject("filled geometry")
        except Reject as exc:
            rejects[str(exc)] += 1
            continue
        covered.add(key)
        for folder, arm in zip(folders, (c, t), strict=True):
            np.savez_compressed(folder / f"{seed}.npz", **arm[0])
        rows.append(
            dict(seed=seed, objects=n, focal=j, areas=[ca, ta], checks=[c[1], t[1]])
        )
        if len(rows) == 8:
            break
    summary = dict(
        rows=rows,
        rejections=rejects,
        feasible_areas=feasible,
        attempted=len(rows) + sum(rejects.values()),
    )
    for f in folders:
        (f / "manifest.json").write_text(json.dumps(summary))
    print(
        cell,
        len(rows),
        [(r["objects"], r["areas"][1]) for r in rows],
        dict(rejects),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    run(**vars(p.parse_args()))
