"""Score one route using its own pooled forecast displacement, fixed train scales and weights."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from jepatrain.placement_eval import intervals


def fit_ridge(features, labels):
    x = np.asarray(features, dtype=np.float64)
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1e-8)
    x = (x - center) / scale
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += x.shape[1]
    return center, scale, np.linalg.solve(gram, x.T @ labels)


def predict(x, solution):
    center, scale, weights = solution
    return np.sum(((x - center) / scale) * weights, axis=-1)


def readout(x, fit_side, y, test_side):
    # Route and illumination axes are flattened only for supervised training.
    # Prediction always maps an individual vector to a scalar independently.
    scores = np.empty(y.shape[:-1])
    static = np.empty_like(scores)
    for side in (0, 1):
        a, b = fit_side == side, test_side == side
        train = x[a].reshape(-1, x.shape[-1])
        labels = np.tile([-1.0, 1.0], len(train) // 2)
        model = fit_ridge(train, labels)
        scores[b] = predict(y[b], model)
        static[b] = predict(np.zeros_like(y[b]), model)
    return scores, static


def measure(s):
    win = lambda v: (1 + np.sign(v)) / 2
    ret, added = win(-s[..., 0]), win(s[..., 1])
    return dict(
        returns=ret,
        additions=added,
        balanced=(ret + added) / 2,
        both=(s[..., 0] < 0) & (s[..., 1] > 0),
        order=win(s[..., 1] - s[..., 0]),
    )


def summarize(s):
    v = measure(s)
    result = {"pooled": {k: intervals(a.mean(1)) for k, a in v.items()}}
    for idx, light in enumerate(("lit", "unshadowed")):
        result[light] = {k: intervals(a[:, idx]) for k, a in v.items()}
    return result


def native_score(rows, stage, old):
    values = []
    for row in rows:
        settings = []
        for light in ("lit", "unshadowed"):
            scores = row[light]
            vals = []
            for mode in ("movie", "still"):
                d = np.asarray(
                    scores[stage][mode] if old else scores[mode][stage], dtype=float
                )
                if d.shape != (2, 2) or not np.isfinite(d).all():
                    raise ValueError("invalid native distances")
                vals.append(d[:, 0] - d[:, 1])
            settings.append(vals)
        values.append(settings)
    return np.asarray(values)


def analyze(manifest, results, old_manifest, old_results):
    stamp = hashlib.sha256(manifest.read_bytes()).hexdigest()
    metadata = json.loads(manifest.read_text())["rows"]
    fit, test = (
        [r for r in metadata if r["set"] == split] for split in ("fit", "test")
    )
    former = json.loads(old_manifest.read_text())["rows"]
    fit_ids = [r["seed"] for r in fit]
    test_ids = [r["seed"] for r in test]
    all_ids = [r["seed"] for r in former] + fit_ids + test_ids
    if len(set(all_ids)) != 480 or (len(former), len(fit), len(test)) != (128, 256, 96):
        raise ValueError("overlapping or incomplete panels")
    side = lambda rows: np.array([r["cell"] % 2 for r in rows])
    if not all(
        np.array_equal(np.bincount(side(rows)), [len(rows) // 2] * 2)
        for rows in (fit, test)
    ):
        raise ValueError("unbalanced side assignment")
    out = {}
    for arm in ("plain0", "plain1"):
        with np.load(results / f"one-movie-{arm}.npz") as f:
            if (
                f["stamp"].item() != stamp
                or list(f["fit_seed"]) != fit_ids
                or list(f["test_seed"]) != test_ids
            ):
                raise ValueError("feature provenance")
            x = f["fit_movie"].astype(float) - f["fit_still"]
            y = f["test_movie"].astype(float) - f["test_still"]
            if (
                x.shape != (256, 2, 384)
                or y.shape != (96, 2, 2, 384)
                or not all(np.isfinite(z).all() for z in (x, y))
            ):
                raise ValueError("invalid feature dimensions")
            if not (
                np.array_equal(f["fit_still"][:, 0], f["fit_still"][:, 1])
                and np.array_equal(f["test_still"][:, :, 0], f["test_still"][:, :, 1])
            ):
                raise ValueError("identical cutoff embeddings differ")
        s, static = readout(x, side(fit), y, side(test))
        obj = json.loads((results / f"{arm}.json").read_text())
        current = [r for r in obj["rows"] if r["split"] == "test"]
        if obj["stamp"] != stamp or [r["seed"] for r in current] != test_ids:
            raise ValueError("native test rows")
        previous = []
        old_stamp = hashlib.sha256(old_manifest.read_bytes()).hexdigest()
        for i in range(0, 128, 16):
            d = json.loads((old_results / f"{arm}-{i:03}.json").read_text())
            if d["stamp"] != old_stamp:
                raise ValueError("native fit provenance")
            previous.extend(d["rows"])
        if [r["seed"] for r in previous] != [r["seed"] for r in former]:
            raise ValueError("native fit rows")
        m = native_score(current, "original", False)
        n = native_score(previous, "100000", True)
        # Axes of the native arrays are layout, lighting, movie/still, route.
        scalar, _ = readout(
            (n[:, :, 0] - n[:, :, 1])[..., None],
            np.array([int(r["hopper"] == "right") for r in former]),
            (m[:, :, 0] - m[:, :, 1])[..., None],
            side(test),
        )
        # Report exact paired test-layout differences as descriptive comparisons.
        sv = measure(s)
        comparison = {}
        for name, alt in (("native", m[:, :, 0]), ("scalar", scalar)):
            av = measure(alt)
            comparison[name] = {
                k: intervals((sv[k].astype(float) - av[k].astype(float)).mean(1))
                for k in sv
            }
        stat = measure(static)
        if not (np.all(stat["balanced"] == 0.5) and np.all(stat["order"] == 0.5)):
            raise ValueError("static control")
        summary = summarize(s)
        out[arm] = dict(
            embedding=summary,
            static=summarize(static),
            native=summarize(m[:, :, 0]),
            scalar=summarize(scalar),
            differences=comparison,
            test_scores=s.tolist(),
            positive=bool(
                all(
                    summary[l]["balanced"][1] > 0.5
                    and min(summary[l][k][0] for k in ("returns", "additions")) > 0.5
                    for l in ("lit", "unshadowed")
                )
            ),
        )
    return dict(test_seed=test_ids, models=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "results", "old_manifest", "old_results"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            analyze(a.manifest, a.results, a.old_manifest, a.old_results),
            indent=1,
            allow_nan=False,
        )
    )
