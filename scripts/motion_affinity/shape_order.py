"""Matched small-stock transfer across departure order and object profile."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from inventory_static.render import Reject
from learned_contributions.departures import footprints
from paired_emptying.film import make


def render(root, cell):
    folder = root / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows, rejected = [], Counter()
    for rank in range(8):
        for n in (3, 4, 5):
            for attempt in range(200):
                sid = (
                    365000000
                    + cell * 200000
                    + (3 * rank + n - 3) * 400
                    + 2 * attempt
                    + (rank + n) % 2
                )
                rng = np.random.default_rng([sid, 350119])
                aspects = np.exp(rng.uniform(np.log(0.6), -np.log(0.6), n))
                aspects[(rank + cell) % n] = 8 if (rank + cell) % 2 else 1 / 8
                clips = {}
                try:
                    for shape, dims in (("cylinder", None), ("box", aspects)):
                        for order in ("near", "far"):
                            z, row = make(
                                sid,
                                cell,
                                n,
                                box_aspects=dims,
                                farthest_first=order == "far",
                            )
                            frames = z["frames"]
                            parts = footprints(frames)
                            assert len(parts) == n
                            if order == "far":
                                assert np.array_equal(
                                    clips[shape + "_near"][0], frames[0]
                                )
                            clips[shape + "_" + order] = frames
                except Reject as exc:
                    rejected[str(exc)] += 1
                    continue
                np.savez_compressed(
                    folder / f"{sid}.npz",
                    **clips,
                    **{k: v for k, v in z.items() if k != "frames"},
                )
                rows.append(dict(**row, rank=rank, attempts=attempt + 1))
                break
            else:
                raise RuntimeError((rank, n, rejected))
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(rejected))) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    render(**vars(p.parse_args()))
