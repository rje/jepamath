"""Pair video-derived supervision across two backgrounds and lock the fitting inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from inventory_static.model import read
from motion_grouping.footprints import motion_target
from motion_affinity.data import label_map


def pack(root, c):
    folder = root / "fit" / f"cell-{c}"
    rows = read(folder / "manifest.json")["rows"]
    assert len(rows) == 64
    src = root.parent / "background-motion/upload" / f"{c}.npz"
    with np.load(src) as z:
        data = {k: list(z[k][z["close"]]) for k in ("im", "label", "sid")}
    arms = {a: list(range(len(data["sid"]))) for a in ("original", "repaint")}
    for row in rows:
        sid = row["seed"]
        with np.load(folder / f"{sid}.npz") as z:
            for a in arms:
                clips = z[a]
                start = clips[0, 0]
                assert np.all(clips[:, 0] == start)
                masks = np.stack([motion_target(f) for f in clips])
                label = label_map(masks).astype(np.uint8)
                for im, lab in (
                    (start, label),
                    (z[a + "_blank"], np.zeros_like(label)),
                ):
                    arms[a].append(len(data["sid"]))
                    data["sid"].append(sid)
                    data["im"].append(im)
                    data["label"].append(lab)
    ids = np.array(data["sid"])
    assert np.array_equal(ids[arms["original"]], ids[arms["repaint"]])
    dest = root / "upload"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(
        dest / f"{c}.npz", keep=np.ones((len(ids), 128, 128), bool), **data, **arms
    )


def finish(root):
    folder = root / "upload"
    ids = []
    for c in range(4):
        with np.load(folder / f"{c}.npz") as z:
            ids.extend(z["sid"][z["original"]].tolist())
    assert len(ids) == 2943 and len({v for v in ids if v // 1_000_000 == 380}) == 256
    for s in (0, 1):
        shutil.copy(
            root.parent / "background-motion/results" / f"full_close-{s}.pt",
            folder / f"start-{s}.pt",
        )
    book = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(folder.iterdir())
    }
    assert len(book) == 6
    (root / "fit-lock.json").write_text(json.dumps(book, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        finish(a.root)
    else:
        pack(a.root, a.cell)
