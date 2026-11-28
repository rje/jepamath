"""Fit a shared candidate score on earlier layouts and assess the frozen readouts on new ones."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from jepatrain.placement_eval import intervals
from site_choice_score import MODELS, trial_measures

# movie, legal candidate, competitor, weight; alternatives 0/1/2 are unchanged/A/B.
PAIRS = (
    (1, 1, 2, 1.0),
    (2, 2, 1, 1.0),
    (1, 1, 0, 0.5),
    (2, 2, 0, 0.5),
    (0, 0, 1, 0.5),
    (0, 0, 2, 0.5),
)


def read(folder, arm):
    rows = []
    for begin in range(0, 128, 16):
        rows.extend(json.loads((folder / f"{arm}-{begin:03}.json").read_text())["rows"])
    if len(rows) != 128 or len({row["seed"] for row in rows}) != 128:
        raise ValueError("missing or repeated layouts")
    return rows


def features(rows, lighting=None):
    if lighting is None:
        return np.stack(
            [
                np.array([r["distances"][k] for r in rows])[:, 0]
                for k in ("movie_16", "still_16", "preaction")
            ],
            axis=-1,
        )
    return np.stack(
        [
            np.array([r["distances"][lighting + "_" + k] for r in rows])
            for k in ("movie", "still", "preaction")
        ],
        axis=-1,
    )


def regress(distances, indexes):
    # Positive indicates the legal candidate has smaller distance. We learn a common cost.
    deltas = np.stack(
        [distances[:, m, wrong] - distances[:, m, ok] for m, ok, wrong, _ in PAIRS],
        axis=1,
    )
    w = np.tile([p[3] for p in PAIRS], len(deltas))
    pos = deltas.reshape(-1, 3)[:, indexes]
    scale = np.sqrt(np.average(pos**2, axis=0, weights=w))
    scale = np.where(scale > 0, scale, 1.0)
    x = np.concatenate([pos, -pos]) / scale
    y = np.repeat([1, 0], len(pos))
    model = LogisticRegression(
        C=1.0, fit_intercept=False, solver="lbfgs", max_iter=1000
    )
    model.fit(x, y, sample_weight=np.tile(w, 2))
    weights = np.zeros(3)
    weights[indexes] = model.coef_[0] / scale
    return weights.tolist()


def fit(folder):
    out = {}
    for arm in MODELS:
        rows = read(folder, arm)
        d = features(rows)
        if d.shape != (128, 3, 3, 3) or not np.isfinite(d).all():
            raise ValueError("bad fit distances")
        out[arm] = dict(
            seeds=[r["seed"] for r in rows],
            native=[1.0, 0.0, 0.0],
            readout=regress(d, [0, 1, 2]),
            static=regress(d, [1, 2]),
        )
    return out


def estimate(folder, weights):
    out = {}
    for arm, params in weights.items():
        rows = read(folder, arm)
        if set(params["seeds"]) & {r["seed"] for r in rows}:
            raise ValueError("test seeds overlap with fit")
        by_light = {}
        raw = {}
        for lighting in ("lit", "unshadowed"):
            d = features(rows, lighting)
            if d.shape != (128, 3, 3, 3) or not np.isfinite(d).all():
                raise ValueError("bad test distances")
            visible = np.array([r["distances"][lighting + "_visible"] for r in rows])
            scores = {
                "visible": visible,
                **{
                    method: d @ params[method]
                    for method in ("native", "readout", "static")
                },
            }
            stats = {k: trial_measures(v) for k, v in scores.items()}
            for metric in (
                "site",
                "site_by_route",
                "both_correct",
                "ordering",
                "return_correct",
                "incoming",
            ):
                if metric not in stats["visible"]:
                    raise ValueError(metric)
            for method in ("native", "readout", "static", "visible"):
                sv = stats[method]
                sv["balanced_presence"] = (sv["return_correct"] + sv["incoming"]) / 2
                # Report each addition route in addition to the layout mean.
                a = scores[method]
                signed = np.stack([a[:, i, 0] - a[:, i, i] for i in (1, 2)], axis=1)
                sv["incoming_by_site"] = (signed > 1e-12) + 0.5 * (
                    np.abs(signed) <= 1e-12
                )
            summary = {
                k: {key: intervals(x) for key, x in v.items()} for k, v in stats.items()
            }
            for method in ("native", "readout", "static"):
                m = summary[method]
                m["qualified"] = (
                    min(x[1] for x in summary["visible"]["site_by_route"]) > 0.75
                )
                m["passes"] = (
                    m["qualified"]
                    and min(
                        m["incoming"][1],
                        m["return_correct"][1],
                        *(x[1] for x in m["site_by_route"]),
                    )
                    > 0.60
                )
            for other in ("static", "native"):
                summary["readout_minus_" + other] = {
                    k: intervals(stats["readout"][k] - stats[other][k])
                    for k in ("site", "incoming", "return_correct", "balanced_presence")
                }
            raw[lighting] = stats
            by_light[lighting] = summary
        by_light["lit_minus_unshadowed"] = {
            method: {
                k: intervals(raw["lit"][method][k] - raw["unshadowed"][method][k])
                for k in ("site", "incoming", "return_correct", "balanced_presence")
            }
            for method in ("native", "readout", "static")
        }
        out[arm] = by_light
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "evaluate"))
    for key in ("rows", "frozen"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    if a.action == "fit":
        fitted = fit(a.rows)
        with a.frozen.open("x") as f:
            json.dump(fitted, f, indent=1, allow_nan=False)
    else:
        result = estimate(a.rows, json.loads(a.frozen.read_text()))
        print(
            json.dumps(
                dict(
                    weights_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),
                    arms=result,
                ),
                indent=1,
                allow_nan=False,
            )
        )
