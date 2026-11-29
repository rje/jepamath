"""Combine previously saved predictions with fixed candidate dispersion estimates."""

import argparse
import json
from pathlib import Path
import numpy as np
from bank_dispersion import STAMP
from direction_pair_results import wins
from jepatrain.placement_eval import intervals
from parent_crosscheck import sha
from site_choice_score import trial_measures


def outcomes(d):
    n = d.shape[1]
    ret_m = d[:, 0, 0, None] - d[:, 0, 1:]
    add_m = d[:, 1:, 0] - np.diagonal(d[:, 1:, 1:], axis1=1, axis2=2)
    sep = add_m - ret_m
    add = wins(add_m).mean(1)
    ret = wins(-ret_m).mean(1)
    v = dict(
        incoming=add,
        correct_return=ret,
        balanced=(add + ret) / 2,
        order=wins(sep).mean(1),
        incoming_margin=add_m.mean(1),
        return_margin=ret_m.mean(1),
        separation=sep.mean(1),
    )
    if n == 3:
        site = trial_measures(d)
        v.update(site=site["site"], site_ordering=site["ordering"])
    return v


def summarize(manifest, forecasts, disp):
    if (
        sha(manifest) != STAMP
        or json.loads((forecasts / "complete.json").read_text())
        != dict(stamp=STAMP, scenes=448)
        or json.loads((disp / "complete.json").read_text())
        != dict(stamp=STAMP, rows=192)
    ):
        raise ValueError("incomplete inputs")
    rows = [r for r in json.loads(manifest.read_text())["rows"] if r["set"] != "fit"]
    ids = [r["seed"] for r in rows]
    stats = {}
    measures = {}
    checks = {}
    for parent in ("plain0", "plain1"):
        saved = json.loads((forecasts / f"{parent}.json").read_text())
        if saved["stamp"] != STAMP or [r["seed"] for r in saved["rows"]] != ids:
            raise ValueError("mismatched forecasts")
        dr = []
        for b in range(0, 192, 16):
            block = json.loads((disp / f"{parent}-{b:03}.json").read_text())
            if block["stamp"] != STAMP:
                raise ValueError("mismatched dispersion")
            dr += block["rows"]
        if [r["seed"] for r in dr] != ids:
            raise ValueError("mismatched evaluation seeds")
        for split, n in (("test", 2), ("ordinary", 3)):
            indices = [i for i, r in enumerate(rows) if r["set"] == split]
            if len(indices) != 96:
                raise ValueError("split count")
            for l in ("lit", "unshadowed"):
                group = f"{parent}/{split}/{l}"
                data = [dr[i][l] for i in indices]
                spread = np.array([r["dispersion"] for r in data])
                pairs = np.array([r["pairs"] for r in data])
                if pairs.shape != (96, n, 12) or not (
                    np.isfinite(pairs).all() and (pairs >= 0).all()
                ):
                    raise ValueError("bank pairs")
                if not np.allclose(pairs.mean(-1), spread, rtol=1e-6, atol=1e-8):
                    raise ValueError("bank pair mean")
                stats[group] = {
                    **{f"bank_{k}": intervals(spread[:, k]) for k in range(n)},
                    "added_minus_unchanged": intervals(
                        spread[:, 1:].mean(1) - spread[:, 0]
                    ),
                    "fraction_added_banks_more_dispersed": intervals(
                        (spread[:, 1:] > spread[:, 0, None]).mean(1)
                    ),
                }
                for name in (
                    "visible",
                    "movie/original",
                    "movie/paired",
                    "still/original",
                    "still/paired",
                ):
                    if name == "visible":
                        d = np.array([r["visible"] for r in data])
                    else:
                        mode, arm = name.split("/")
                        d = np.array([saved["rows"][i][l][mode][arm] for i in indices])
                    if d.shape != (96, n, n) or not np.isfinite(d).all():
                        raise ValueError("forecast distances")
                    corrected = d - 0.5 * spread[:, None, :]
                    a, b = outcomes(d), outcomes(corrected)
                    key = group + "/" + name
                    checks[key] = float(
                        np.max(np.abs(b["separation"] - a["separation"]))
                    )
                    if checks[key] > 1e-13 or not np.array_equal(
                        a["order"], b["order"]
                    ):
                        raise ValueError("paired ordering changed")
                    if n == 3 and not np.array_equal(
                        a["site_ordering"], b["site_ordering"]
                    ):
                        raise ValueError("paired site order changed")
                    shift = a["incoming_margin"] - b["incoming_margin"]
                    if not np.allclose(
                        shift,
                        0.5 * (spread[:, 0] - spread[:, 1:].mean(1)),
                        rtol=0,
                        atol=1e-13,
                    ):
                        raise ValueError("correction sign")
                    measures[key] = {
                        kind: {k: intervals(v) for k, v in vals.items()}
                        for kind, vals in (
                            ("native", a),
                            ("corrected", b),
                            ("paired_change", {k: b[k] - a[k] for k in a}),
                        )
                    }
    return dict(dispersion=stats, scores=measures, order_separation_check=checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("manifest", "forecasts", "disp"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            summarize(a.manifest, a.forecasts, a.disp), allow_nan=False, indent=1
        )
    )
