"""A separate, explicitly count-supervised diagnostic on frozen image embeddings."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from inventory_material.residual import features
from inventory_material.analyze import describe, opposed


def measurements(image):
    components, n = label(image, np.ones((3, 3)))
    sizes = np.bincount(components.ravel())[1:]
    area = image.sum()
    padded = np.pad(image, 1)
    perimeter = sum(np.diff(padded, axis=i).sum() for i in (0, 1))
    return [
        area,
        perimeter,
        perimeter / np.sqrt(area),
        sizes.max(),
        sizes.min(),
        *features(image),
    ]


def extract(root):
    ids = []
    rows = []
    for f in sorted(root.glob("cell-*/manifest.json")):
        for r in json.loads(f.read_text())["rows"]:
            with np.load(f.parent / f"{r['seed']}.npz") as z:
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                mask = (
                    abs(z["frames"].astype(np.int16) - z["empty"]).max(-1) > 10
                ) & keep
                rows.append([[measurements(m) for m in pair] for pair in mask])
            ids.append(r["seed"])
    return np.array(ids), np.array(rows)


def analyze(root):
    keys = ("confirmation", "confirm-dom", "confirm-dis")
    geometries = [extract(root / k) for k in keys]
    cross = np.load(root / "cross-confirm/cross-cues.npz")
    shortcut = cross["hits"][..., 0]
    assert np.array_equal(cross["left"], geometries[1][0]) and np.array_equal(
        cross["right"], geometries[2][0]
    )
    train = np.tile(np.arange(64) < 48, 4)
    rng = np.random.default_rng(145612)
    draws64 = rng.integers(64, size=(10000, 64))
    draws128 = rng.integers(128, size=(10000, 128))
    y = np.broadcast_to([0, 1], (int(train.sum()), 5, 2))
    flips = np.random.default_rng(145613).integers(2, size=(*y.shape[:2], 1))
    labels = {"count_labels": y, "shuffled_labels": y ^ flips}

    def fit_predict(xs, tree=False):
        x = xs[0][train]
        dim = x.shape[-1]
        out = {}
        for key, yy in labels.items():
            net = (
                HistGradientBoostingClassifier(
                    max_iter=100,
                    max_leaf_nodes=7,
                    min_samples_leaf=30,
                    early_stopping=False,
                    random_state=0,
                )
                if tree
                else make_pipeline(
                    StandardScaler(), LogisticRegression(C=1, max_iter=1500)
                )
            )
            net.fit(x.reshape(-1, dim), yy.ravel())
            hits = []
            for t in (xs[0][~train], *xs[1:]):
                prob = net.predict_proba(t.reshape(-1, dim))[:, 1].reshape(t.shape[:-1])
                gap = (prob - 0.5) * np.array([-1, 1])
                hits.append((gap > 0) + 0.5 * (gap == 0))
            a, b, c = hits
            crossed = np.stack([b, c], axis=1)
            out[key] = dict(
                within=describe(a.mean(1), draws64),
                cross=describe(crossed.mean((1, 2)), draws128),
                dominant=describe(b.mean(1), draws128),
                dispersed=describe(c.mean(1), draws128),
                opposed=opposed(crossed, shortcut, draws128),
            )
        return out

    geo = [v for _, v in geometries]
    result = dict(
        geometry_linear=fit_predict(geo),
        geometry_tree=fit_predict(geo, True),
        encoders={},
    )
    for s in (0, 1):
        f = np.load(root / "results" / f"plain{s}.npz")
        names = ("ordinary", "dominant", "dispersed")
        for k, (seeds, _) in zip(names, geometries, strict=True):
            assert np.array_equal(f[k], seeds)
        result["encoders"][str(s)] = {
            k: fit_predict([f[n + "_embedding_" + k] for n in names])
            for k in ("native", "original", "shifted")
        }
    (root / "readout-summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for s, v in result["encoders"].items():
        print(
            "linear",
            s,
            [
                (m, round(a["count_labels"]["cross"]["balanced"][0] * 100, 1))
                for m, a in v.items()
            ],
        )
    for k in ("geometry_linear", "geometry_tree"):
        print(k, round(result[k]["count_labels"]["cross"]["balanced"][0] * 100, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(p.parse_args().root)
