"""Paired cylinder and rectangle movies with equal material per object and identical removals."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from inventory_static.render import Reject
from learned_contributions.departures import footprints
from paired_emptying.film import make


def run(root, cell, bank, ranks, stretch=8.0):
    folder = root / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    rejected = Counter()
    for rank in range(ranks):
        for n in (2, 3, 4, 5):
            for attempt in range(200):
                sid = (
                    bank * 1000000
                    + cell * 200000
                    + (4 * rank + n - 2) * 400
                    + 2 * attempt
                    + (rank + n) % 2
                )
                rng = np.random.default_rng([sid, 350119])
                aspects = np.exp(rng.uniform(np.log(0.6), -np.log(0.6), n))
                aspects[(rank + cell) % n] = (
                    stretch if (rank + cell) % 2 else 1 / stretch
                )
                try:
                    cyl, row = make(sid, cell, n)
                    rect, rrow = make(sid, cell, n, box_aspects=aspects)
                except Reject as e:
                    rejected[str(e)] += 1
                    continue
                assert row == rrow
                props = []
                for obj in (cyl, rect):
                    parts = footprints(obj["frames"])
                    assert len(parts) == n
                    ratios = []
                    for m in parts:
                        y, x = np.where(m)
                        h, w = np.ptp(y) + 1, np.ptp(x) + 1
                        ratios.append(max(h, w) / min(h, w))
                    props.append(max(ratios))
                for k in ("empty", "hopper", "box", "ring", "endpoints"):
                    assert np.array_equal(cyl[k], rect[k])
                np.savez_compressed(folder / f"{sid}.npz", **cyl, rect=rect["frames"])
                rows.append(dict(**row, rank=rank, attempts=attempt + 1, aspect=props))
                break
            else:
                raise RuntimeError((cell, rank, n, rejected))
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(rejected))) + "\n"
    )
    print(cell, len(rows), rejected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    p.add_argument("bank", type=int)
    p.add_argument("ranks", type=int)
    p.add_argument("--stretch", type=float, default=8.0)
    run(**vars(p.parse_args()))
