"""Matched correspondence clips with narrow or varied quantities in each camera cell."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from center_lesson.render import paths
from inventory_static.render import Reject
from resize_lesson.render import build


def run(root, base, cell, layouts):
    if layouts % 4:
        raise ValueError("balance the four layout roles within each cell")
    dst = root / f"cell-{cell}"
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    rejected = Counter()
    for attempt in range(8 * layouts):
        seed = base + 10000 * cell + attempt
        # Each quartet has two unchanged layouts and one from each adjacent range.
        offset = (0, -1, 1, 0)[(len(rows) + cell) % 4]
        stocks = (3,) * 4 + (4,) * 4
        counts = tuple(v + offset for v in stocks)
        try:
            narrow, na, _ = build(seed, cell, False, paths, stocks)
            wide, wa, _ = (
                build(seed, cell, False, paths, counts) if offset else (narrow, na, [])
            )
        except Reject as exc:
            rejected[str(exc)] += 1
            continue
        assert np.array_equal(narrow["empty"], wide["empty"])
        for arm, data in (("narrow", narrow), ("varied", wide)):
            directory = dst / arm
            directory.mkdir(exist_ok=True)
            np.savez_compressed(directory / f"{seed}.npz", **data)
        rows.append(dict(seed=seed, offset=offset, narrow=na, varied=wa))
        print(seed, offset, len(rows), flush=True)
        if len(rows) == layouts:
            break
    assert len(rows) == layouts
    (dst / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=rejected)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for key in ("base", "cell", "layouts"):
        p.add_argument(key, type=int)
    run(**vars(p.parse_args()))
