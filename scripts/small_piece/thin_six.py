"""Seal fresh six-piece evaluation pictures and object-removal references."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from inventory_material.exact import render_stocks
from motion_grouping.footprints import difference
from small_piece.thin_start import start, Reject


def run(root, cell, base_seed=285000000):
    if base_seed not in (
        285000000,
        286000000,
        293000000,
        294000000,
        297000000,
        301000000,
        302000000,
        304000000,
        306000000,
        307000000,
        316000000,
        317000000,
    ):
        raise ValueError("Unknown registered six-piece stream")
    dest = root / f"cell-{cell}"
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    rejected = Counter()
    for i in range(32):
        near = bool(i % 2)
        for attempt in range(1200):
            seed = base_seed + cell * 150000 + i * 1200 + attempt
            try:
                physical, data, row = start(seed, cell, 6, near)
            except Reject as exc:
                rejected[str(exc)] += 1
                continue
            base, centers, ordinary, small = physical
            refs = []
            for arm, dims in enumerate((ordinary, small)):
                pieces = list(zip(centers, dims, strict=True))
                imgs, _ = render_stocks(
                    base, 0.018, [pieces[:j] + pieces[j + 1 :] for j in range(6)]
                )
                ref = np.stack([difference(data["images"][arm], im) for im in imgs])
                assert np.array_equal(ref[-1], data["ref"][arm])
                assert not (ref.sum(0) > 1).any() and (ref.sum((1, 2)) >= 8).all()
                refs.append(ref)
            data["objects"] = np.stack(refs)
            np.savez_compressed(dest / f"{seed}.npz", **data)
            rows.append(row)
            break
    assert len(rows) == 32
    (dest / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=rejected)))
    print(cell, len(rows), rejected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    p.add_argument("--base-seed", type=int, default=285000000)
    run(**vars(p.parse_args()))
