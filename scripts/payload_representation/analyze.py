"""Fit the fixed linear diagnostic; resample dependent classes and models by complete layout."""

import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from jepatrain.placement_eval import intervals
from site_choice_score import wins
from paired_future_train import atomic_json
from parent_crosscheck import sha
from postlanding_score import read


def margins(train, test):
    x = train.reshape(-1, train.shape[-1]).astype(np.float64)
    mean = x.mean(0)
    x -= mean
    scale = np.sqrt((x * x).sum(1).mean())
    if not scale > 0:
        raise ValueError("Constant training features")
    x /= scale
    y = np.tile([1.0, -1.0, 1.0, -1.0], len(train))
    k = x @ x.T
    k.flat[:: len(k) + 1] += 0.01 * np.diag(k).mean()
    coef = x.T @ solve(k, y - y.mean(), assume_a="pos", check_finite=True)
    # The repeated-control feature is exactly zero: use the same fitted intercept.
    intercept = y.mean() - mean @ coef / scale
    return test.astype(np.float64) @ (coef / scale) + intercept, float(intercept)


def metrics(m):
    if m.ndim != 2 or m.shape[1] != 4 or not np.isfinite(m).all():
        raise ValueError("Invalid diagnostic margins")
    out = {}
    for i, name in ((0, "incoming"), (2, "outgoing")):
        a, b = wins(m[:, i]), wins(-m[:, i + 1])
        out[name + "_loaded"] = a
        out[name + "_empty"] = b
        out[name + "_balanced"] = (a + b) / 2
        out[name + "_ranking"] = wins(m[:, i] - m[:, i + 1])
    return out


def run(data, features, out):
    m = read(data / "manifest.json")
    cert = read(features / "features.json")
    if sha(data / "manifest.json") != cert["manifest"]:
        raise ValueError("Mismatched feature extraction")
    allscores = {}
    scores = {}
    raw = {}
    for name in ("plain0", "plain1", "random0", "random1"):
        z = {}
        for family in ("79", "98"):
            p = features / f"{name}-{family}.npz"
            if sha(p) != cert["files"][p.name]:
                raise ValueError("Changed extracted features")
            with np.load(p) as v:
                if v["seeds"].tolist() != [r["seed"] for r in m["panels"][family]]:
                    raise ValueError("Layout order")
                z[family] = v["features"]
                if z[family].shape != (256, 4, 7680):
                    raise ValueError("Wrong feature dimensions")
        half = np.arange(256) % 64 < 32
        predictions, intercept = margins(z["79"], z["98"])
        mixed, mix_intercept = margins(z["98"][half], z["98"][~half])
        raw[name] = dict(
            incoming_only=predictions.tolist(),
            incoming_only_intercept=intercept,
            mixed=mixed.tolist(),
            mixed_intercept=mix_intercept,
        )
        for b in (intercept, mix_intercept):
            rep = metrics(np.full((256, 4), b))
            if any(
                (rep[k] != 0.5).any()
                for k in ("incoming_balanced", "outgoing_balanced")
            ):
                raise ValueError("Invalid static control")
        scores[name] = {
            k: metrics(scoreset)
            for k, scoreset in (
                ("incoming_only", predictions),
                ("incoming_only_common_half", predictions[~half]),
                ("mixed", mixed),
            )
        }
        allscores[name] = {
            condition: {k: intervals(v) for k, v in ms.items()}
            for condition, ms in scores[name].items()
        }
    delta = {}
    for idx in (0, 1):
        a, b = scores[f"plain{idx}"], scores[f"random{idx}"]
        delta[str(idx)] = {
            cond: {k: intervals(v - b[cond][k]) for k, v in a[cond].items()}
            for cond in a
        }
    decisions = {}
    for c in ("incoming_only", "mixed"):
        classes = [
            sign + "_" + label
            for sign in ("incoming", "outgoing")
            for label in ("loaded", "empty")
        ]
        gates = [
            all(allscores[f"plain{i}"][c][k][1] > 0.60 for k in classes) for i in (0, 1)
        ]
        gain = [
            all(
                delta[str(i)][c][k][1] > 0
                for k in ("incoming_balanced", "outgoing_balanced")
            )
            for i in (0, 1)
        ]
        decisions[c] = dict(absolute=gates, positive_gain_over_random=gain)
    engineered = np.asarray([r["foreground_area"] for r in m["panels"]["98"]]) - 195
    out.mkdir(exist_ok=True, parents=True)
    atomic_json(out / "margins.json", dict(rows=m["panels"]["98"], models=raw))
    atomic_json(
        out / "summary.json",
        dict(
            models=allscores,
            paired_vs_random=delta,
            criteria=decisions,
            foreground={k: intervals(v) for k, v in metrics(engineered).items()},
            manifest=cert["manifest"],
        ),
    )
    print(decisions)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "features", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.data, a.features, a.out)
