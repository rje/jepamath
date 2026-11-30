"""Build paired training views from auditable forward and reversed observed motion."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
from dense_motion.data import window
from motion_grouping.footprints import motion_target, difference
from motion_affinity.data import label_map
from inventory_static.model import read


def cache(root, c):
    assert read(root / "pilot.json")["eligible"]
    with np.load(root.parent / "dense-motion/upload" / f"{c}.npz") as z:
        arrays = {k: list(z[k][z["wide"]]) for k in ("im", "label", "keep", "sid")}
    controls = {k: list(range(len(arrays["sid"]))) for k in ("compact", "thin")}
    folder = root / "fit" / f"cell-{c}"
    rows = read(folder / "manifest.json")["rows"]
    assert len(rows) == 64
    used = 0
    for row in rows:
        sid = row["seed"]
        focal = row["focal"]
        with np.load(folder / f"{sid}.npz") as z:
            keep = window(z)
            views = {}
            for arm in controls:
                clips = z[arm]
                targets = np.stack([motion_target(f) for f in clips])
                im = clips[0, 0]
                visible = difference(im, z["empty"]) & keep
                support = targets.any(0)
                assert (
                    np.all(targets.sum(0) <= 1)
                    and (visible & support).sum() >= 0.98 * (visible | support).sum()
                )
                views[arm] = [(im, label_map(targets).astype(np.uint8))]
                end = clips[focal, -1]
                targets[focal] = motion_target(clips[focal, ::-1])
                if np.all(targets.sum(0) <= 1) and np.array_equal(
                    difference(end, z["empty"]) & keep, targets.any(0)
                ):
                    views[arm].append((end, label_map(targets).astype(np.uint8)))
            take = min(map(len, views.values()))
            used += take == 2
            for arm, frames in views.items():
                for im, lab in frames[:take]:
                    controls[arm].append(len(arrays["sid"]))
                    for k, v in (
                        ("im", im),
                        ("label", lab),
                        ("keep", keep),
                        ("sid", sid),
                    ):
                        arrays[k].append(v)
    ids = np.array(arrays["sid"])
    assert np.array_equal(ids[controls["compact"]], ids[controls["thin"]])
    dst = root / "upload"
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst / f"{c}.npz", **arrays, **controls)
    print(c, len(controls["compact"]), used, flush=True)


def finish(root):
    book = {}
    fit = set()
    pilot = set()
    images = 0
    for c in range(4):
        p = root / "upload" / f"{c}.npz"
        with np.load(p) as z:
            ids = z["sid"][z["thin"]]
            fit.update(ids.tolist())
            images += len(ids)
        pilot.update(
            r["seed"] for r in read(root / "pilot" / f"cell-{c}/manifest.json")["rows"]
        )
        book[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    assert not fit & pilot and len(fit) == 896
    (root / "fit-lock.json").write_text(json.dumps(book, indent=2) + "\n")
    print(len(fit), images)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        finish(a.root)
    else:
        cache(a.root, a.cell)
