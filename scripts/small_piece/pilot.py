"""Generate paired videos with one independently qualified, smaller moving piece."""

import argparse, json
from pathlib import Path
import numpy as np
from geometry_lesson.render import shoot, Reject


def run(root, base, cell, per_cell, tiny=False):
    if tiny and per_cell % 8:
        raise ValueError("Use all four counts in each projected-area band")
    folders = [root / arm / f"cell-{cell}" for arm in ("ordinary", "small")]
    for f in folders:
        f.mkdir(exist_ok=True, parents=True)
    stats = []
    rejects = {}
    for offset in range(per_cell * 200):
        seed = base + 10000 * cell + offset
        n = 2 + len(stats) % 4
        try:
            lo, hi = (
                ((11, 19) if len(stats) % 8 < 4 else (20, 29)) if tiny else (30, 41)
            )
            scale = (0.0035, 0.0085) if tiny else (0.008, 0.012)
            c, t, metadata = shoot(
                seed, cell, n, False, False, shrink=True, shrink_range=scale
            )
            j = metadata["focal"]
            ca, ta = (int(item[0]["reference"][j].sum()) for item in (c, t))
            if ca < 50 or not lo <= ta <= hi:
                raise Reject("projected focal area")
        except Reject as err:
            key = str(err)
            rejects[key] = rejects.get(key, 0) + 1
            continue
        for folder, (data, metrics) in zip(folders, (c, t), strict=True):
            np.savez_compressed(folder / f"{seed}.npz", **data)
        stats.append(
            dict(seed=seed, objects=n, focal=j, areas=[ca, ta], checks=[c[1], t[1]])
        )
        if len(stats) == per_cell:
            break
    assert len(stats) == per_cell and per_cell % 4 == 0
    for f in folders:
        (f / "manifest.json").write_text(
            json.dumps(dict(rows=stats, rejections=rejects))
        )
    print(cell, len(stats), sum(rejects.values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for arg in ("base", "cell", "per_cell"):
        p.add_argument(arg, type=int)
    p.add_argument("--tiny", action="store_true")
    run(**vars(p.parse_args()))
