"""Construct smaller grow/add edit pairs with the same constraints as the archived hard edit."""

import argparse
import json
from pathlib import Path

import numpy as np
from inventory_static.model import read
from inventory_static.render import scene
from perimeter_edit.render import create
from quantity_extension.render import signature


def run(root, dest, family, cell):
    folder = root / family / f"cell-{cell}"
    other = root.parent / "matched-emptying" / family / f"cell-{cell}"
    out = dest / family / f"cell-{cell}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for row, src in zip(
        read(folder / "manifest.json")["rows"],
        read(other / "manifest.json")["rows"],
        strict=True,
    ):
        sid = row["seed"]
        assert sid == src["seed"]
        base = scene(sid, cell)
        displays = []
        pixels = []
        keys = []
        sources = []
        with np.load(folder / f"{sid}.npz") as ez, np.load(other / f"{sid}.npz") as oz:
            keep = ez["box"].repeat(8, 0).repeat(8, 1) & ~ez["hopper"]
            for j in range(len(row["displays"])):
                for role, (book, z) in enumerate(((row, ez), (src, oz))):
                    b = book["displays"][j][role]
                    xy = np.asarray(b["xy_m"])
                    hd = np.asarray(b["half_extents_m"])
                    assert len(xy) == 4
                    parts = list(zip(xy, hd[:, :2], strict=True))
                    rng = np.random.default_rng([sid, 354109, j, role])
                    edit = create(
                        base,
                        parts,
                        z["frames"][j, role],
                        z["empty"],
                        keep,
                        rng,
                        initial_count=4,
                    )
                    if edit is None:
                        continue
                    ims, meta = edit
                    t = meta["target"]
                    height = row["height_m"] / 2
                    gxy = xy.copy()
                    gd = hd.copy()
                    gxy[t] = meta["grown_center"]
                    gd[t, :2] = meta["grown_dims"]
                    axy = [*xy.tolist(), meta["added_center"]]
                    ad = [*hd.tolist(), [*meta["new_dims"], height]]
                    pair = [
                        dict(xy_m=gxy.tolist(), half_extents_m=gd.tolist()),
                        dict(xy_m=axy, half_extents_m=ad),
                    ]
                    sig = [
                        signature(
                            (np.abs(im.astype(np.int16) - ez["empty"]).max(-1) > 10)
                            & keep
                        )
                        for im in ims[1:]
                    ]
                    assert [a[0] for a in sig] == [4, 5] and sig[0][1:3] == sig[1][1:3]
                    displays.append(pair)
                    keys.append(list(sig[0][1:3]))
                    pixels.append(ims[1:])
                    sources.append([j, role])
            if pixels:
                np.savez_compressed(
                    out / f"{sid}.npz",
                    frames=pixels,
                    **{k: ez[k] for k in ("box", "hopper", "ring", "empty")},
                )
                rows.append(
                    dict(
                        seed=sid,
                        height_m=row["height_m"],
                        displays=displays,
                        signatures=keys,
                        sources=sources,
                    )
                )
    (out / "manifest.json").write_text(json.dumps(dict(rows=rows)) + "\n")
    print(cell, family, len(rows), sum(len(r["displays"]) for r in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("family")
    p.add_argument("cell", type=int)
    run(**vars(p.parse_args()))
