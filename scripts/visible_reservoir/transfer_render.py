"""Render fresh closed-tray movies at fixed physical totals for the reference-swap test."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from inventory_static.render import Reject
from visible_reservoir.pilot import build


def run(root, cell, count, base):
    assert count % 4 == 0 and count <= 64
    for total in (4, 5, 6):
        dest = root / f"total-{total}" / f"cell-{cell}"
        dest.mkdir(parents=True, exist_ok=True)
        rejected = Counter()
        rows = []
        for i in range(2500):
            sid = base + (total - 4) * 100000 + cell * 10000 + i
            n = len(rows)
            try:
                arrays, row = build(
                    sid, cell, total, (n + cell) % 2, (n // 2 + cell) % 2
                )
            except Reject as e:
                rejected[str(e)] += 1
                continue
            if n:
                arrays.pop("movie")
            np.savez_compressed(dest / f"{sid}.npz", **arrays)
            rows.append(row)
            if len(rows) == count:
                break
        assert len(rows) == count, (total, cell, rejected)
        (dest / "manifest.json").write_text(
            json.dumps(dict(rows=rows, rejected=rejected))
        )
        print(total, cell, len(rows), rejected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--base", type=int, default=289000000)
    run(**vars(p.parse_args()))
