"""Add spacing-matched movie views to the unaltered paint-diversity fitting schedule."""

import argparse, json, hashlib, shutil
from pathlib import Path
import numpy as np
from inventory_static.model import read


def cache(root, c):
    with np.load(root.parent / "paint-diversity/upload" / f"{c}.npz") as z:
        data = {k: list(z[k][z["paint"]]) for k in ("im", "label", "keep", "sid")}
    arms = {arm: list(range(len(data["sid"]))) for arm in ("wide", "close")}
    with np.load(root.parent / "dense-motion/upload" / f"{c}.npz") as z:
        close = z["close"]
        ids = z["sid"]
        base = z["wide"]
        inds = np.flatnonzero(close)
        assert len(inds) == 64
        for i in inds:
            (j,) = base[ids[base] == ids[i]]
            for arm, k in (("wide", j), ("close", i)):
                arms[arm].append(len(data["sid"]))
                for key in data:
                    data[key].append(z[key][k])
    assert np.array_equal(
        np.array(data["sid"])[arms["wide"]], np.array(data["sid"])[arms["close"]]
    )
    dest = root / "upload"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / f"{c}.npz", **data, **arms)


def finish(root):
    folder = root / "upload"
    assert read(root.parent / "full-frame/summary.json")["important"]
    for s in (0, 1):
        shutil.copyfile(
            root.parent / "paint-diversity/results" / f"paint-{s}.pt",
            folder / f"start-{s}.pt",
        )
    files = sorted(folder.iterdir())
    assert len(files) == 6
    (root / "fit-lock.json").write_text(
        json.dumps(
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            indent=2,
        )
        + "\n"
    )
    count = 0
    for c in range(4):
        with np.load(folder / f"{c}.npz") as z:
            count += len(z["close"])
    assert count == 2431
    print(count, "views per arm")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        finish(a.root)
    else:
        cache(a.root, a.cell)
