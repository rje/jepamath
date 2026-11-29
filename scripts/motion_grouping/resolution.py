"""Exact best IoU when the predicted object must be a union of whole image cells."""

import argparse, json
from pathlib import Path
import numpy as np


def best(mask, width):
    # For every number of selected cells, the top occupied cells maximize the intersection.
    a = mask.reshape(128 // width, width, 128 // width, width).sum((1, 3))
    v = np.sort(a[a > 0])[::-1]
    overlap = v.cumsum()
    union = mask.sum() + width**2 * np.arange(1, len(v) + 1) - overlap
    return float((overlap / union).max())


def run(root):
    result = {}
    for split in ("box-test", "cylinder-test"):
        rows = []
        small = []
        near = []
        for f in sorted((root / split).glob("cell-*/manifest.json")):
            for r in json.loads(f.read_text())["rows"]:
                with np.load(f.parent / f"{r['seed']}.npz") as z:
                    masks = z["reference"]
                    per = np.array(
                        [[best(mask, w) for w in (8, 4, 2)] for mask in masks]
                    )
                    rows.append(per.mean(0))
                    s = masks.sum((1, 2)) <= 64
                    n = np.array([m["nearest_px"] for m in r["measures"]]) <= 8
                    if s.any():
                        small.append(per[s].mean(0))
                    if n.any():
                        near.append(per[n].mean(0))
        assert len(rows) == 128
        result[split] = {
            key: {str(w): float(v) for w, v in zip((8, 4, 2), np.mean(x, axis=0))}
            for key, x in [("all", rows), ("small", small), ("near", near)]
        }
    (root / "resolution.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
