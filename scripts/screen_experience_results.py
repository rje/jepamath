"""Absolute visible eligibility and paired ordinary comparisons for the two direct-experience arms."""

import argparse
from pathlib import Path
import numpy as np
from jepatrain.placement_eval import intervals
from mixed_motion_results import measure
from paired_future_train import atomic_json
from screen_experience import read, identity


def analyze(manifest, folder, arm, step, complete=True):
    stamp = identity(manifest, arm)
    if complete and read(folder / "complete.json") != {
        "stamp": stamp,
        "parent": arm,
        "steps": 100000,
    }:
        raise ValueError("Incomplete fit")
    raw = {}
    stats = {}
    for method in ("starting", "permuted", "intact"):
        rec = read(
            folder
            / ("original.json" if method == "starting" else f"{method}-{step:06}.json")
        )
        if rec["stamp"] != stamp or (
            method != "starting" and (rec["treatment"] != method or rec["step"] != step)
        ):
            raise ValueError("Ordinary score identity")
        raw[method] = {}
        stats[method] = {}
        for phase, modes in rec["scenes"].items():
            for light, views in modes.items():
                key = f"{phase}/{light}"
                vals = {
                    v: measure(views[v], "ordinary")
                    for v in ("movie", "still", "visible", "pre")
                }
                for k in ("site", "balanced"):
                    if not np.allclose(vals["pre"][k], 0.5):
                        raise ValueError("Pre-action scores leaked")
                vals["movie_minus_still"] = {
                    k: v.astype(float) - vals["still"][k].astype(float)
                    for k, v in vals["movie"].items()
                }
                raw[method][key] = vals["movie"]
                stats[method][key] = {
                    mode: {k: intervals(v) for k, v in x.items()}
                    for mode, x in vals.items()
                }
    eligible = {}
    contrasts = {}
    for phase in ("early", "late"):
        for light in ("lit", "unshadowed"):
            key = f"{phase}/{light}"
            v = stats["intact"][key]
            eligible[key] = {
                "revealed": min(x[1] for x in v["visible"]["site_by_route"]) > 0.75,
                "site": min(x[1] for x in v["movie"]["site_by_route"]) > 0.60,
                "incoming": v["movie"]["incoming"][1] > 0.60,
                "return": v["movie"]["return_correct"][1] > 0.60,
            }
    for a, b in (
        ("intact", "permuted"),
        ("intact", "starting"),
        ("permuted", "starting"),
    ):
        contrasts[f"{a}_minus_{b}"] = {
            cond: {
                k: intervals(v.astype(float) - raw[b][cond][k].astype(float))
                for k, v in row.items()
            }
            for cond, row in raw[a].items()
        }
    return dict(
        parent=arm,
        step=step,
        stamp=stamp,
        by_method=stats,
        contrasts=contrasts,
        criteria=eligible,
        ordinary_visible_pass=all(all(v.values()) for v in eligible.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("arm", choices=("plain0", "plain1"))
    p.add_argument("step", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    atomic_json(a.out, analyze(a.manifest, a.folder, a.arm, a.step))
