"""Two observed paths with an identical ending and opposite members of its close pair moving."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from visible_approach.render import layout
from inventory_static.render import Reject


def pair(seed, cell, *, step_fraction=1.0, alternate_palette=False):
    a, ra = layout(
        seed, cell, step_fraction=step_fraction, alternate_palette=alternate_palette
    )
    b, rb = layout(
        seed,
        cell,
        move_neighbor=True,
        step_fraction=step_fraction,
        alternate_palette=alternate_palette,
    )
    j = ra["neighbor"]
    n = ra["n"]
    assert (j, n) == (rb["neighbor"], rb["n"])
    order = np.arange(n)
    order[0], order[j] = j, 0
    if not np.array_equal(a["frames"][-1], b["frames"][-1]) or not np.array_equal(
        a["reference"], b["reference"][order]
    ):
        raise Reject("nonidentical endpoint or references")
    assert all(np.array_equal(a[k], b[k]) for k in ("box", "ring", "hopper"))
    assert not np.array_equal(a["frames"][-4:-1], b["frames"][-4:-1])
    return dict(
        frames=np.stack((a["frames"], b["frames"])),
        reference=a["reference"],
        **{k: a[k] for k in ("box", "ring", "hopper")},
    ), dict(
        seed=seed,
        n=n,
        neighbor=j,
        gap=ra["gap"],
        spans=[ra["last_four_span"], rb["last_four_span"]],
        clearance=min(x["minimum_swept_clearance"] for x in (ra, rb)),
        motion_iou=[ra["motion_iou"], rb["motion_iou"]],
    )


def run(root, base, cell, per_stratum):
    folder = root / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    counts = Counter()
    fails = Counter()
    for i in range(9900):
        seed = base + 10000 * cell + i
        key = seed % 8
        if counts[key] >= per_stratum:
            continue
        try:
            data, r = pair(seed, cell)
        except Reject as e:
            fails[str(e)] += 1
            continue
        np.savez_compressed(folder / f"{seed}.npz", **data)
        rows.append(r)
        counts[key] += 1
        if len(rows) == 8 * per_stratum:
            break
    assert len(rows) == 8 * per_stratum
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejections=fails)))
    print(cell, len(rows), fails, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("base", "cell", "per_stratum"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
