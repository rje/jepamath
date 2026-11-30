"""Hold paths, roles and final images fixed while narrowing the last four-frame span."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from mover_identity.render import pair
from inventory_static.render import Reject


def run(root, base, cell, per_stratum, alternate_palette=False):
    folder = root / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    counts = Counter()
    rejections = Counter()
    for i in range(9900):
        seed = base + 10000 * cell + i
        if counts[seed % 8] >= per_stratum:
            continue
        try:
            usual, a = pair(seed, cell, alternate_palette=alternate_palette)
            slow, b = pair(
                seed, cell, step_fraction=0.25, alternate_palette=alternate_palette
            )
        except Reject as e:
            rejections[str(e)] += 1
            continue
        assert all(
            np.array_equal(usual[k], slow[k])
            for k in ("reference", "box", "ring", "hopper")
        )
        assert np.array_equal(
            usual["frames"][:, [0, 1, 2, 3, 4, 8]],
            slow["frames"][:, [0, 1, 2, 3, 4, 8]],
        )
        spans = np.array([a["spans"], b["spans"]])
        assert (spans[0] > 0).all()
        if not ((spans[1] > 0) & (spans[1] < spans[0])).all():
            raise Reject("invalid sampling span")
        # Store the single shared movie and the three alternative poses in each history.
        np.savez_compressed(
            folder / f"{seed}.npz", **usual, slow=slow["frames"][:, 5:8]
        )
        rows.append(
            dict(
                seed=seed,
                n=a["n"],
                neighbor=a["neighbor"],
                gap=a["gap"],
                spans=spans.tolist(),
            )
        )
        counts[seed % 8] += 1
        if len(rows) == 8 * per_stratum:
            break
    assert len(rows) == 8 * per_stratum
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejections=rejections))
    )
    print(cell, len(rows), rejections, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("base", "cell", "per_stratum"):
        p.add_argument(k, type=int)
    p.add_argument("--alternate-palette", action="store_true")
    run(**vars(p.parse_args()))
