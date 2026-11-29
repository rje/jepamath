"""Can a supervised observer match static banks from total area and outline length alone?"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from inventory_static.layout import indices


def measure(path):
    seed = int(path.stem)
    _, bank, query = indices()
    with np.load(path) as scene:
        order = np.concatenate([query[3, :, :, 0].ravel(), bank.ravel()])
        image = scene["frames"][order]
        tray = scene["box"].repeat(8, 0).repeat(8, 1) & ~scene["hopper"]
        mask = (np.abs(image.astype(np.int16) - scene["empty"]).max(-1) > 10) & tray
    area = mask.sum((1, 2))
    padded = np.pad(mask, ((0, 0), (1, 1), (1, 1)))
    perimeter = sum(np.diff(padded, axis=i).sum((1, 2)) for i in (1, 2))
    return seed, np.stack([area, perimeter, perimeter / np.sqrt(area)], axis=-1)


def data(root):
    files = []
    for cell in sorted((root / "test").glob("cell-*")):
        rows = json.loads((cell / "manifest.json").read_text())["rows"]
        files.extend(cell / f"{row['seed']}.npz" for row in rows)
    with ProcessPoolExecutor(6) as pool:
        seeds, features = zip(*pool.map(measure, files, chunksize=4))
    assert len(set(seeds)) == len(seeds) == 256
    return np.array(seeds), np.stack(features)


def hits(margin):
    return (margin > 0) + 0.5 * (margin == 0)


def run(fit, test, out):
    train_seeds, train = data(fit)
    test_seeds, x = data(test)
    assert not (set(train_seeds) & set(test_seeds))
    control = np.load(test / "test-controls.npz")
    assert np.array_equal(test_seeds, control["seeds"])
    weights = control["weights"].reshape(256, 2, 4, 4, 4)
    assert np.allclose(weights.sum((2, 3, 4)), 1)
    # One exposure per distinct stock, including exactly one of its four bank jitters.
    examples = np.r_[np.arange(8), np.arange(8, 40, 4)]
    labels = np.r_[np.repeat([0, 1], 4), np.repeat([0, 1], 4)]
    targets = np.tile(labels, len(train))
    draws = np.random.default_rng(133947).integers(256, size=(10000, 256))

    def summary(rows):
        values = np.c_[rows, rows.mean(1)]
        ci = np.quantile(values[draws].mean(1), [0.025, 0.975], axis=0)
        return {
            k: [a, lo, hi]
            for k, a, lo, hi in zip(("three", "four", "balanced"), values.mean(0), *ci)
        }

    results = {}
    for name, cols in {
        "area": [0],
        "perimeter": [1],
        "outline_over_sqrt_area": [2],
        "combined": [0, 1, 2],
    }.items():
        model = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=7,
            min_samples_leaf=30,
            early_stopping=False,
            random_state=0,
        )
        model.fit(
            train[:, examples][:, :, cols].reshape(len(targets), len(cols)), targets
        )
        pred = model.predict_proba(x[:, :, cols].reshape(-1, len(cols)))[:, 1].reshape(
            256, 40
        )
        query = pred[:, :8].reshape(256, 2, 4)
        bank = pred[:, 8:].reshape(256, 2, 4, 4)
        sign = np.array([1.0, -1.0])
        three, four = [
            np.abs(query[:, :, :, None, None] - bank[:, None, None, c]).mean(-1)
            for c in (0, 1)
        ]
        margin = four[:, :, :, None, :] - three[:, :, :, :, None]
        bank_hits = hits(margin * sign[None, :, None, None, None])
        direct = hits((0.5 - query) * sign[None, :, None])
        results[name] = dict(
            bank_match=summary((weights * bank_hits).sum((2, 3, 4))),
            direct_classification=summary(direct.mean(2)),
        )
    out.write_text(
        json.dumps(
            {
                "fit": str(fit),
                "test": str(test),
                "layouts_each": 256,
                "unique_fit_stocks": len(targets),
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("fit", "test", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
