"""Independent pixel checks and shortcut behavior for the object-removal images."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label, find_objects

MODES = ("middle", "small", "large")
NAMES = ("area", "perimeter", "largest", "smallest", "aspect", "span")


def inputs(root):
    result = {k: [] for k in MODES}
    seeds = []
    for f in sorted(root.glob("cell-*/manifest.json")):
        for row in json.loads(f.read_text())["rows"]:
            seeds.append(row["seed"])
            with np.load(f.parent / f"{row['seed']}.npz") as z:
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                for mode in MODES:
                    mask = (
                        np.abs(z[mode].astype(np.int16) - z["empty"]).max(-1) > 10
                    ) & keep
                    cues = []
                    for pair in mask:
                        vals = []
                        for c, im in enumerate(pair):
                            cc, n = label(im, np.ones((3, 3)))
                            assert n == (1 if mode == "middle" else 2) + c
                            areas = np.bincount(cc.ravel())[1:]
                            boxes = find_objects(cc)
                            sides = [
                                (a.stop - a.start, b.stop - b.start) for a, b in boxes
                            ]
                            edge = sum(
                                np.count_nonzero(np.diff(np.pad(im, 1), axis=i))
                                for i in (0, 1)
                            )
                            vals.append(
                                [
                                    im.sum(),
                                    edge,
                                    areas.max(),
                                    areas.min(),
                                    max(max(q) / min(q) for q in sides),
                                    np.ptp(np.argwhere(im), axis=0).sum() + 2,
                                ]
                            )
                        assert vals[0][:2] == vals[1][:2]
                        cues.append(vals)
                    result[mode].append(cues)
    return np.array(seeds), {k: np.array(v) for k, v in result.items()}


def run(left, right, dest, n):
    ia, a = inputs(left)
    ib, b = inputs(right)
    assert len(ia) == len(ib) == n and np.array_equal(
        ia // 10000 % 100, ib // 10000 % 100
    )
    results = {}
    sup = {}
    for mode in MODES:
        v = []
        for q, bank in ((a[mode], b[mode]), (b[mode], a[mode])):
            d = np.abs(q[:, :, :, None, None, :] - bank[:, None, None, :, :, :]).mean(3)
            signed = (d[:, :, :, 1] - d[:, :, :, 0]) * np.array([1, -1])[
                None, None, :, None
            ]
            v.append((signed > 0) + 0.5 * (signed == 0))
        h = np.stack(v, axis=1)
        assert np.all(h[..., :2] == 0.5)
        results[mode] = {
            k: dict(lower=float(x[0]), higher=float(x[1]))
            for k, x in zip(NAMES, h.mean((0, 1, 2)).T, strict=True)
        }
        sup[mode] = h
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "isolation-cues.npz", left=ia, right=ib, **sup)
    (dest / "isolation-cues.json").write_text(
        json.dumps(dict(pairs=n, methods=results), indent=2)
    )
    print(
        {
            m: {k: round(np.mean(list(v.values())), 3) for k, v in data.items()}
            for m, data in results.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("left", "right", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("n", type=int)
    run(**vars(p.parse_args()))
