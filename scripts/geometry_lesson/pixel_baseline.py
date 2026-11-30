"""A single threshold learned from RGB motion footprints, followed by component counting."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label, find_objects
from instance_discovery.detect import match
from motion_grouping.analyze import describe


def chroma(im):
    return im.max(axis=-1) - im.min(axis=-1)


def calibrate(folder):
    fg = np.zeros(256, dtype=np.int64)
    bg = fg.copy()
    for f in sorted(folder.glob("cell-*/manifest.json")):
        for rec in json.loads(f.read_text())["rows"]:
            with np.load(f.parent / f"{rec['seed']}.npz") as z:
                clips = z["clips"].astype(np.int16)
                initial = clips[:, 0]
                m = (
                    (abs(initial - clips[:, 4]).max(-1) > 10)
                    & (abs(initial - clips[:, 8]).max(-1) > 10)
                ).any(0)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                vals = chroma(initial[0])
                fg += np.bincount(vals[keep & m], minlength=256)
                bg += np.bincount(vals[keep & ~m], minlength=256)
    tp = np.cumsum(fg[::-1])[::-1]
    fp = np.cumsum(bg[::-1])[::-1]
    iou = tp / (fg.sum() + fp)
    return int(iou.argmax()), float(iou.max())


def predict(im, keep, cut):
    cc, n = label((chroma(im) >= cut) & keep, np.ones((3, 3)))
    pieces = [i for i, sl in enumerate(find_objects(cc), 1) if (cc[sl] == i).sum() >= 8]
    return np.array([cc == i for i in pieces], bool).reshape(-1, 128, 128)


def reference(z, k, j, im, keep):
    if k in ("box", "cylinder"):
        return z["reference"][j * (j - 1) // 2 : j * (j + 1) // 2]
    data = (abs(im.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
    cc, n = label(data, np.ones((3, 3)))
    assert n == 3 + j % 2
    return np.stack([cc == i for i in range(1, n + 1)])


def run(root):
    cut, iou = calibrate(root.parent / "grouping/fit")
    arrays = {}
    for k in ("box", "cylinder", "dominant", "dispersed"):
        rows = []
        for f in sorted((root / k).glob("cell-*/manifest.json")):
            for r in json.loads(f.read_text())["rows"]:
                with np.load(f.parent / f"{r['seed']}.npz") as z:
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    row = []
                    for j, im in enumerate(z["frames"].reshape(-1, 128, 128, 3)):
                        p = predict(im, keep, cut)
                        t = reference(z, k, j, im, keep)
                        row.append([len(t), len(p), match(p, t)])
                    rows.append(row)
        assert len(rows) == 128
        arrays[k] = np.array(rows)
    arrays["material"] = np.concatenate(
        [arrays[k] for k in ("dominant", "dispersed")], axis=1
    )
    report = {}
    draws = np.random.default_rng(162003).integers(128, size=(10000, 128))
    for k, a in arrays.items():
        n, p, m = np.moveaxis(a, -1, 0)
        report[k] = dict(
            exact=describe((p == n).mean(1), draws),
            mask_f1=describe(2 * m.sum(1) / (p + n).sum(1), draws),
        )
    (root / "pixel-baseline.json").write_text(
        json.dumps(dict(cut=cut, training_pixel_iou=iou, panels=report), indent=2)
    )
    print(cut, iou, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
