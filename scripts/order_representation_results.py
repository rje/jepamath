"""Fit fixed scene-held-out paired ridge readouts and a shared route permutation null."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from jepatrain.placement_eval import intervals

LIGHTS = ("lit", "unshadowed")
STAGES = ("context", "prediction", "corrected")


def splits(rows):
    folds = np.full(len(rows), -1)
    sides = np.array([r["hopper"] for r in rows])
    for start in (1, 2):
        for side in ("left", "right"):
            indices = sorted(
                [
                    i
                    for i, r in enumerate(rows)
                    if r["start"] == start and r["hopper"] == side
                ],
                key=lambda i: rows[i]["seed"],
            )
            if len(indices) != 32:
                raise ValueError("unbalanced scene cell")
            folds[indices] = np.arange(len(indices)) % 4
    return folds, sides


def classify(X, signs, folds, sides):
    # X is the within-layout incoming minus returning difference for two light renders.
    n, light_count, channels = X.shape
    output = np.zeros((n, light_count, signs.shape[1]))
    for side in ("left", "right"):
        for fold in range(4):
            a = (sides == side) & (folds != fold)
            b = (sides == side) & (folds == fold)
            train = X[a].astype(np.float64).reshape(-1, channels)
            scale = np.maximum(np.sqrt(np.square(train).mean(0)), 1e-8)
            train /= scale
            test = X[b].astype(np.float64).reshape(-1, channels) / scale
            kernel = train @ train.T / channels + np.eye(len(train))
            cross = test @ train.T / channels
            # The ridge fit is linear in the randomized training labels, allowing exact batched refits.
            dual_map = np.linalg.solve(kernel, cross.T).T
            predictions = dual_map @ np.repeat(signs[a], light_count, axis=0)
            output[b] = (
                predictions.reshape(b.sum(), light_count, -1) * signs[b, None, :]
            )
    return (1 + np.sign(output)) / 2


def analyze(manifest, results):
    stamp = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if json.loads((results / "complete.json").read_text()) != {
        "layouts": 128,
        "stamp": stamp,
    }:
        raise ValueError("missing completion marker")
    rows = json.loads(manifest.read_text())["rows"]
    folds, sides = splits(rows)
    signs = np.random.default_rng(17329).choice([-1.0, 1.0], size=(len(rows), 1000))
    signs[:, 0] = 1.0
    pooled, summaries, all_oof = [], {}, {}
    for i in (0, 1):
        chunks = []
        for begin in range(0, len(rows), 16):
            with np.load(results / f"plain{i}-{begin:03}.npz") as d:
                if d["stamp"].item() != stamp or list(d["seeds"]) != [
                    r["seed"] for r in rows[begin : begin + 16]
                ]:
                    raise ValueError("misaligned features")
                chunks.append(d["x"])
        x = np.concatenate(chunks)
        if (
            x.shape != (128, 2, 2, 3, 384)
            or not np.isfinite(x).all()
            or x[:, :, 1].any()
        ):
            raise ValueError("feature or static controls")
        for j, stage in enumerate(STAGES):
            acc = classify(x[:, :, 0, j], signs, folds, sides)
            # Static features are all zero, hence zero ridge weights/scores for any training labels.
            static = classify(x[:, :, 1, j], signs[:, :1], folds, sides)
            if not np.all(static == 0.5):
                raise ValueError("non-chance static control")
            grouped = acc.mean(1)
            values = grouped.mean(0)
            pooled.append(values)
            name = f"plain{i}/{stage}"
            summaries[name] = {
                "pooled": intervals(grouped[:, 0]),
                "by_light": {l: intervals(acc[:, k, 0]) for k, l in enumerate(LIGHTS)},
                "by_fold": [float(grouped[folds == f, 0].mean()) for f in range(4)],
                "static_accuracy": float(static.mean()),
                "permutation_p": float(
                    (1 + (values[1:] >= values[0]).sum()) / len(values)
                ),
                "null_95th_percentile": float(np.quantile(values[1:], 0.95)),
            }
            all_oof[name] = acc[:, :, 0].tolist()
    null = np.array(pooled)[:, 1:].max(0)
    for name, s in summaries.items():
        s["max_stat_p"] = float((1 + (null >= s["pooled"][0]).sum()) / 1000)
        s["positive"] = bool(
            s["max_stat_p"] <= 0.05 and all(v[0] > 0.5 for v in s["by_light"].values())
        )
    return dict(
        by_stage=summaries,
        folds=folds.tolist(),
        seeds=[r["seed"] for r in rows],
        observed_oof=all_oof,
        null_max95=float(np.quantile(null, 0.95)),
        permutations=999,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    print(json.dumps(analyze(a.manifest, a.results), indent=1, allow_nan=False))
