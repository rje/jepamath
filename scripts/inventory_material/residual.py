"""Select secondary geometry comparisons on development and keep that choice for confirmation."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label

NAMES = ("second_largest_area", "largest_aspect_ratio", "spatial_span")


def features(image):
    cc, n = label(image, np.ones((3, 3)))
    areas = np.bincount(cc.ravel())[1:]
    aspects = []
    for i in range(1, n + 1):
        xy = np.array(np.nonzero(cc == i))
        size = np.ptp(xy, axis=1) + 1
        aspects.append(size.max() / size.min())
    extent = np.ptp(np.array(np.nonzero(image)), axis=1) + 1
    return [np.sort(areas)[-2], max(aspects), extent.sum()]


def scores(x):
    hits = []
    for i in range(5):
        distances = np.abs(x[i, :, None, None, :] - x[np.arange(5) != i][None]).mean(1)
        signed = (distances[:, 1] - distances[:, 0]) * np.array([1, -1])[:, None]
        hits.append((signed > 0) + 0.5 * (signed == 0))
    return np.array(hits)


def run(root, development=None):
    rows = []
    ids = []
    for manifest in sorted(root.glob("cell-*/manifest.json")):
        for rec in json.loads(manifest.read_text())["rows"]:
            with np.load(manifest.parent / f"{rec['seed']}.npz") as z:
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                mask = (
                    np.abs(z["frames"].astype(np.int16) - z["empty"]).max(-1) > 10
                ) & keep
                x = np.array([[features(img) for img in group] for group in mask])
                rows.append(scores(x))
                ids.append(rec["seed"])
    assert len(set(ids)) == len(ids) == (32 if development is None else 256)
    result = np.stack(rows)
    metrics = {
        n: dict(zip(("three", "four"), result[..., j].mean((0, 1)).tolist()))
        for j, n in enumerate(NAMES)
    }
    winner = (
        NAMES[int(np.argmax(result.mean((0, 1, 2))))]
        if development is None
        else json.loads(development.read_text())["selected"]
    )
    np.savez_compressed(root / "residual.npz", seeds=ids, hits=result)
    out = dict(layouts=len(ids), metrics=metrics, selected=winner)
    (root / "residual.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--development", type=Path)
    run(**vars(p.parse_args()))
