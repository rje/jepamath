"""Recompute old-position masks from the beginning, middle and end of saved clips."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt


def audit(root, expected):
    rows = []
    counts = []
    seeds = []
    max_extent = 0
    neighbors = []
    areas = []
    for f in sorted(root.glob("cell-*/manifest.json")):
        items = json.loads(f.read_text())["rows"]
        assert len(items) == expected // 4
        for r in items:
            with np.load(f.parent / f"{r['seed']}.npz") as z:
                arr = z["clips"].astype(np.int16)
                n = r["objects"]
                counts.append(n)
                seeds.append(r["seed"])
                assert arr.shape == (n, 9, 128, 128, 3) and np.all(
                    arr[:, 0] == arr[0, 0]
                )
                changed = np.any(abs(arr[:, [4, 8]] - arr[:, 0, None]) > 10, axis=-1)
                targets = np.all(changed, axis=1)
                truth = z["reference"]
                assert not (truth.sum(0) > 1).any()
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                assert not (targets & ~keep).any()
                for i, (t, g) in enumerate(zip(targets, truth)):
                    other = truth[np.arange(n) != i].any(0)
                    areas.append(int(g.sum()))
                    neighbors.append(float(distance_transform_edt(~other)[g].min()))
                    rows.append(float((t & g).sum() / (t | g).sum()))
                    assert not (t & other).any()
                    max_extent = max(
                        max_extent, int(np.ptp(np.argwhere(g), axis=0).max())
                    )
    assert len(set(seeds)) == len(counts) == expected and min(rows) >= 0.95
    assert np.array_equal(np.bincount(counts)[2:6], np.repeat(expected // 4, 4))
    out = dict(
        layouts=expected,
        clips=len(rows),
        min_iou=min(rows),
        mean_iou=float(np.mean(rows)),
        pixels=sorted([min(areas), max(areas)]),
        max_extent=max_extent,
        close_targets=int(np.sum(np.array(neighbors) <= 8)),
        count_histogram=np.bincount(counts)[2:6].tolist(),
    )
    (root / "audit.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("expected", type=int)
    audit(**vars(p.parse_args()))
