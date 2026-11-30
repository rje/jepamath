"""Keep earlier fitting scenes and match every added paint view by physical layout."""

import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np
from dense_motion.data import window
from inventory_static.model import read
from motion_affinity.data import label_map
from motion_grouping.footprints import motion_target


def cache(root, c):
    with np.load(root.parent / "thin-motion/upload" / f"{c}.npz") as z:
        data = {k: list(z[k][z["thin"]]) for k in ("im", "label", "keep", "sid")}
    arms = {k: list(range(len(data["sid"]))) for k in ("replay", "paint")}
    folder = root / "fit" / f"cell-{c}"
    rows = read(folder / "manifest.json")["rows"]
    assert len(rows) == 96
    for r in rows:
        sid = r["seed"]
        with np.load(folder / f"{sid}.npz") as z:
            indices = []
            for arm in ("original", "paint"):
                clips = z[arm]
                lab = label_map(np.stack([motion_target(f) for f in clips])).astype(
                    np.uint8
                )
                im = clips[0, 0]
                assert np.all(clips[:, 0] == im)
                indices.append(len(data["sid"]))
                for k, v in (
                    ("im", im),
                    ("label", lab),
                    ("keep", window(z)),
                    ("sid", sid),
                ):
                    data[k].append(v)
            arms["replay"].extend([indices[0], indices[0]])
            arms["paint"].extend(indices)
    assert np.array_equal(
        np.asarray(data["sid"])[arms["replay"]], np.asarray(data["sid"])[arms["paint"]]
    )
    dest = root / "upload"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / f"{c}.npz", **data, **arms)


def finish(root):
    folder = root / "upload"
    for s in (0, 1):
        shutil.copyfile(
            root.parent / "thin-motion/results" / f"thin-{s}.pt",
            folder / f"start-{s}.pt",
        )
    files = sorted(folder.iterdir())
    assert len(files) == 6
    lock = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (root / "fit-lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    ids = set()
    images = 0
    for c in range(4):
        with np.load(folder / f"{c}.npz") as z:
            i = z["sid"][z["paint"]]
            ids.update(i.tolist())
            images += len(i)
    assert len(ids) == 1280 and images == 2175
    print(len(ids), images)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        finish(a.root)
    else:
        cache(a.root, a.cell)
