"""Measure changes in visible object size and elongation between training and transfer panels."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label


def metrics(mask):
    y, x = np.where(mask)
    h = int(y.max() - y.min() + 1)
    w = int(x.max() - x.min() + 1)
    return [int(mask.sum()), max(h, w) / min(h, w), max(h, w)]


def extract(folder, kind):
    rows = []
    for f in sorted(folder.glob("cell-*/manifest.json")):
        for rec in json.loads(f.read_text())["rows"]:
            with np.load(f.parent / f"{rec['seed']}.npz") as z:
                if kind == "material":
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    masks = (
                        abs(z["frames"].astype(np.int16) - z["empty"]).max(-1) > 10
                    ) & keep
                    for m in masks.reshape(-1, 128, 128):
                        cc, n = label(m, np.ones((3, 3)))
                        rows.extend(metrics(cc == j) for j in range(1, n + 1))
                else:
                    rows.extend(metrics(m) for m in z["reference"])
    return np.array(rows)


def run(root):
    train = extract(root.parent / "grouping/fit", "train")
    names = ["area", "aspect", "longest_side"]
    out = {}
    for k, folder in [
        ("training", None),
        ("box", root / "box"),
        ("cylinder", root / "cylinder"),
        ("dominant", root.parent / "material/confirm-dom"),
        ("dispersed", root.parent / "material/confirm-dis"),
    ]:
        rows = (
            train
            if folder is None
            else extract(
                folder, "material" if k in ("dominant", "dispersed") else "range"
            )
        )
        out[k] = dict(
            objects=len(rows),
            measurements={
                name: dict(
                    minimum=float(x.min()),
                    median=float(np.median(x)),
                    maximum=float(x.max()),
                    fraction_above_training_max=float((x > train[:, j].max()).mean()),
                    fraction_below_training_min=float((x < train[:, j].min()).mean()),
                )
                for j, (name, x) in enumerate(zip(names, rows.T, strict=True))
            },
        )
    (root / "shape-support.json").write_text(json.dumps(out, indent=2))
    print([(k, v["measurements"]["aspect"]) for k, v in out.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
