"""Freeze an occupancy threshold on the historical timing scenes and evaluate new layouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from jepatrain.placement_eval import intervals


def read(root, arm):
    records = []
    for begin in range(0, 128, 16):
        path = root / f"{arm}-{begin:03}.json"
        records.extend(json.loads(path.read_text())["rows"])
    seeds = [r["seed"] for r in records]
    if len(seeds) != 128 or len(set(seeds)) != 128:
        raise ValueError("expected 128 independent layouts")
    return seeds, records


def win(x):
    return (x > 0).astype(float) + 0.5 * (x == 0)


def fit(m):
    # Axis 1 is return, then incoming. Higher margins favor adding an object.
    vals = np.unique(m)
    cut = np.r_[
        np.nextafter(vals[0], -np.inf),
        (vals[1:] + vals[:-1]) / 2,
        np.nextafter(vals[-1], np.inf),
        0.0,
    ]
    utility = (
        win(cut[:, None] - m[:, 0]).mean(1) + win(m[:, 1] - cut[:, None]).mean(1)
    ) / 2
    ties = np.flatnonzero(utility == utility.max())
    return float(cut[ties[np.argmin(np.abs(cut[ties]))]])


def outcomes(ret, inc, threshold):
    rr = win(threshold - ret).reshape(len(ret), -1).mean(1)
    ii = win(inc - threshold).reshape(len(inc), -1).mean(1)
    return np.stack((rr, ii, (rr + ii) / 2), axis=1)


def evaluate(ret, inc, cut):
    native = outcomes(ret, inc, 0)
    adjusted = outcomes(ret, inc, cut)
    return dict(
        native=intervals(native),
        frozen=intervals(adjusted),
        difference=intervals(adjusted - native),
    )


def freeze(root):
    out = {}
    for arm in ("control", "treatment"):
        seeds, rows = read(root, arm)
        d = np.array([r["distances"]["movie_16"] for r in rows])[:, :2]
        m = d[:, :, 0] - d[:, :, 1]
        cut = fit(m)
        out[arm] = dict(cut=cut, seeds=seeds, fit=evaluate(m[:, 0], m[:, 1], cut))
    return out


def transfer(root, study, fits):
    out = {}
    for arm, record in fits.items():
        seeds, rows = read(root, arm)
        if set(seeds) & set(record["seeds"]):
            raise ValueError("calibration data overlap with test scenes")
        cut = record["cut"]
        if study == "site":
            d = np.array([r["distances"]["movie_16"] for r in rows])[:, 0]
            ret = d[:, 0, 0, None] - d[:, 0, 1:]
            inc = np.stack([d[:, i, 0] - d[:, i, i] for i in (1, 2)], axis=1)
            out[arm] = {"approach": evaluate(ret, inc, cut)}
        elif study == "tempo":
            out[arm] = {}
            for stage, key, speed in [
                ("original_approach", 64, 0),
                ("slower_approach", 76, 1),
            ]:
                d = np.array([r["distances"][f"movie_{key}"] for r in rows])[
                    :, 3 * speed : 3 * speed + 2
                ]
                m = d[:, :, 0] - d[:, :, 1]
                out[arm][stage] = evaluate(m[:, 0], m[:, 1], cut)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", choices=("fit", "tempo", "site"))
    ap.add_argument("results", type=Path)
    ap.add_argument("frozen", type=Path)
    args = ap.parse_args()
    if args.study == "fit":
        obj = freeze(args.results)
        with args.frozen.open("x") as f:
            json.dump(obj, f, indent=1, allow_nan=False)
        for arm, item in obj.items():
            print(arm, item["cut"], item["fit"]["frozen"])
    else:
        obj = transfer(args.results, args.study, json.loads(args.frozen.read_text()))
        print(
            json.dumps(
                dict(
                    metrics=["return", "incoming", "balanced"],
                    arms=obj,
                    fit_sha256=hashlib.sha256(args.frozen.read_bytes()).hexdigest(),
                ),
                indent=1,
            )
        )
