"""Seal RGB clips and spatial crops, excluding simulator records and palette labels."""

import argparse, io, json, tarfile
from pathlib import Path
import numpy as np
from geometry_lesson.stage import add, digest
from inventory_static.model import read, sha


def stage(root):
    cells = read(root / "fit/audit.json")
    assert len(cells) == 4 and all(
        c["layouts"] == 64 and c["min_iou"] >= 0.95 and c["mean_contrast_gap"] >= 8
        for c in cells
    )
    sets = {k: [] for k in ("low", "high")}
    (root / "bundle").mkdir(exist_ok=True)
    with tarfile.open(root / "bundle/scenes.tar", "w") as tar:
        for c in cells:
            for name, h in c["files"]:
                p = root / "fit" / f"cell-{c['cell']}" / name
                assert sha(p) == h
                with np.load(p) as z:
                    for arm in sets:
                        b = io.BytesIO()
                        np.savez_compressed(
                            b,
                            clips=z[arm],
                            **{k: z[k] for k in ("box", "hopper", "ring")},
                        )
                        value = b.getvalue()
                        add(tar, arm + "/" + name, value)
                        sets[arm].append([name, digest(value)])
        lock = {}
        for arm, rows in sets.items():
            assert len(set(n for n, h in rows)) == len(rows) == 256
            value = json.dumps(rows).encode()
            add(tar, arm + "/manifest.json", value)
            lock[arm] = digest(value)
    (root / "test-lock.json").write_text(
        json.dumps(
            {p.name: sha(p) for p in sorted((root / "test").glob("cell-*/*.npz"))},
            indent=2,
        )
        + "\n"
    )
    assert len(read(root / "test-lock.json")) == 128
    lock["test"] = sha(root / "test-lock.json")
    Path(__file__).with_name("paint-lock.json").write_text(
        json.dumps(lock, indent=2) + "\n"
    )
    print("sealed", len(sets["low"]), "paired videos", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    stage(**vars(p.parse_args()))
