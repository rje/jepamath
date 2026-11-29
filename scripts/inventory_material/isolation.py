"""Rerender the same middle objects alone and with each shared object."""

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import label
from inventory_material.exact import render_stocks, scene

MODES = ("middle", "small", "large", "full", "shared")


def selected(parts, mode):
    if mode == "middle":
        return parts[2:]
    if mode == "small":
        return parts[1:]
    if mode == "large":
        return parts[:1] + parts[2:]
    if mode == "full":
        return parts
    return parts[:2]


def layout(args):
    src, dest, rec, cell = args
    sid = rec["seed"]
    base = scene(sid, cell)
    h = rec["height_m"]
    with np.load(src / f"{sid}.npz") as z:
        baseline = z["frames"]
        empty = z["empty"]
        box = z["box"]
        hopper = z["hopper"]
        ring = z["ring"]
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    parts = []
    for pair in rec["displays"]:
        for disp in pair:
            extent = np.array(disp["half_extents_m"])
            assert np.allclose(extent[:, 2], h / 2)
            parts.append(list(zip(np.array(disp["xy_m"]), extent[:, :2], strict=True)))
    output = {}
    signatures = {}
    core = 1e5
    for idx, mode in enumerate(MODES):
        stocks = [selected(v, mode) for v in parts]
        images, seg = render_stocks(base, h, stocks)
        images = images.reshape(5, 2, 128, 128, 3)
        if mode == "full" and not np.array_equal(images, baseline):
            raise ValueError("Full-scene reproduction failed")
        if mode == "shared" and not np.array_equal(images[:, 0], images[:, 1]):
            raise ValueError("Shared objects diverged")
        masks = (abs(images.astype(np.int16) - empty).max(-1) > 10) & keep
        signatures[mode] = []
        for j, pol in enumerate(masks):
            sums = []
            volumes = []
            for c, mask in enumerate(pol):
                n = 2 if mode == "shared" else (1, 2, 2, 3)[idx] + c
                assert label(mask, np.ones((3, 3)))[1] == n
                bits = np.pad(mask, 1).astype(int)
                sums.append(
                    [
                        int(mask.sum()),
                        int(sum(np.abs(np.diff(bits, axis=k)).sum() for k in (0, 1))),
                    ]
                )
                s = stocks[2 * j + c]
                volumes.append(sum(4 * a * b * h for _, (a, b) in s))
                m = seg[2 * j + c, :: seg.shape[1] // 128, :: seg.shape[2] // 128]
                core = min(
                    core, min(int(((m == i) & keep).sum()) for i in range(1, n + 1))
                )
            if sums[0] != sums[1] or not np.isclose(
                volumes[0], volumes[1], rtol=1e-9, atol=0
            ):
                raise ValueError("Matched material diverged")
            signatures[mode].append(sums[0])
        if mode not in ("full", "shared"):
            output[mode] = images
    assert core >= 8
    np.savez_compressed(
        dest / f"{sid}.npz", **output, box=box, hopper=hopper, ring=ring, empty=empty
    )
    return dict(seed=sid, min_core=core, signatures=signatures)


def run(src, dest, n):
    for f in sorted(src.glob("cell-*/manifest.json")):
        cell = int(f.parent.name.split("-")[1])
        folder = dest / f.parent.name
        folder.mkdir(exist_ok=True, parents=True)
        data = json.loads(f.read_text())["rows"]
        assert len(data) == n // 4
        with ProcessPoolExecutor(4) as pool:
            rows = list(pool.map(layout, [(f.parent, folder, r, cell) for r in data]))
        (folder / "manifest.json").write_text(json.dumps(dict(rows=rows)))
        print(cell, len(rows), min(i["min_core"] for i in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("n", type=int)
    run(**vars(p.parse_args()))
