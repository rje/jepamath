"""Prepare matched single-picture fitting sets with labels derived from moving pixels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from inventory_static.model import read
from learned_contributions.departures import footprints
from motion_affinity.data import label_map
from motion_grouping.footprints import motion_target


def window(z):
    return z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]


def collect(root, cell, split):
    home = root.parent
    folder = root / ("upload" if split == "fit" else "held")
    folder.mkdir(parents=True, exist_ok=True)
    raw = read(home / "motion-affinity" / split / f"{cell}.json")
    records = {(r["style"], r["seed"]): r for r in raw}
    arrays = {k: [] for k in ("im", "label", "keep", "sid", "close")}

    def add(im, regions, keep, sid, close):
        assert np.all(regions.sum(0) <= 1) and not np.any(regions & ~keep)
        for k, v in zip(
            arrays,
            (im, label_map(regions).astype(np.uint8), keep, sid, close),
            strict=True,
        ):
            arrays[k].append(v)

    for style, sid in records:
        if style == "rect":
            bank = home / "grouping" / ("fit" if split == "fit" else "dev")
        else:
            bank = home / "gap-lesson" / ("fit" if split == "fit" else "pilot") / style
        with np.load(bank / f"cell-{cell}" / f"{sid}.npz") as z:
            clips = z["clips"]
            add(
                clips[0, 0],
                np.stack([motion_target(f) for f in clips]),
                window(z),
                sid,
                style == "narrow",
            )
    removed = (
        home
        / "paired-emptying"
        / ("fit" if split == "fit" else "validation")
        / f"cell-{cell}"
    )
    for r in read(removed / "manifest.json")["rows"][: 32 if split == "fit" else 16]:
        sid = r["seed"]
        with np.load(removed / f"{sid}.npz") as z:
            frames = z["frames"]
            parts = footprints(frames)
            n = len(parts)
            for j in (0, n // 2, n):
                add(frames[9 * j], parts[j:], window(z), sid, False)
    ids = np.array(arrays["sid"])
    wide = np.flatnonzero(~np.array(arrays["close"]))
    supp = wide.copy()
    for rank, j in enumerate(np.flatnonzero(arrays["close"])):
        (partner,) = np.flatnonzero(ids[wide] == ids[j])
        if (rank + cell) % 2 == 0:
            supp[partner] = j
    assert np.array_equal(ids[wide], ids[supp])
    np.savez_compressed(folder / f"{cell}.npz", **arrays, wide=wide, supp=supp)


def summarize(root):
    out = {}
    all_ids = {}
    for split, folder in (("fit", "upload"), ("held", "held")):
        counts = {}
        all_ids[split] = set()
        for cell in range(4):
            with np.load(root / folder / f"{cell}.npz") as z:
                ids = z["sid"]
                truth = z["label"]
                all_ids[split].update(ids.tolist())
                for arm in ("wide", "supp"):
                    vals = counts.setdefault(arm, np.zeros(5, int))
                    for j in z[arm]:
                        lab = truth[j]
                        areas = np.bincount(lab.ravel())[1:]
                        near = 0
                        for i in np.flatnonzero(areas) + 1:
                            other = (lab != 0) & (lab != i)
                            if (
                                other.any()
                                and (
                                    distance_transform_edt(~other)[lab == i] <= 3
                                ).any()
                            ):
                                near += 1
                        vals += [
                            1,
                            len(areas),
                            sum((areas >= 40) & (areas <= 68)),
                            near,
                            int(not lab.any()),
                        ]
        out[split] = {
            k: dict(
                zip(("images", "objects", "size_40_68", "close", "blank"), map(int, v))
            )
            for k, v in counts.items()
        }
    assert not all_ids["fit"] & all_ids["held"]
    for arm in ("wide", "supp"):
        assert out["fit"][arm]["size_40_68"] > 0 and out["fit"][arm]["blank"] > 0
    assert out["fit"]["supp"]["close"] > out["fit"]["wide"]["close"]
    out["parents"] = {k: len(v) for k, v in all_ids.items()}
    out["sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((root / "upload").glob("*.npz"))
    }
    (root / "audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summarize(a.root)
    else:
        for split in ("fit", "held"):
            collect(a.root, a.cell, split)
