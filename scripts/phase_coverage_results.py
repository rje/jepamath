"""Predeclared absolute open gates and paired early/late coverage contrasts."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from jepatrain.placement_eval import intervals
from mixed_motion_results import measure
from pair_occupancy import measures as pair_measures
from parent_crosscheck import sha
from paired_future_train import atomic_json

PHASES = ("early", "late")
LIGHTS = ("lit", "unshadowed")


def summarize(manifest, results, arm, step, *, require_complete=True):
    stamp = hashlib.sha256((sha(manifest) + arm).encode()).hexdigest()
    if require_complete and json.loads((results / "complete.json").read_text()) != {
        "stamp": stamp,
        "steps": 100000,
        "parent": arm,
    }:
        raise ValueError("Incomplete phase run")
    methods = {}
    raw = {}
    for method in ("starting", "early", "varied"):
        f = results / (
            "original.json" if method == "starting" else f"{method}-{step:06}.json"
        )
        rec = json.loads(f.read_text())
        if rec["stamp"] != stamp:
            raise ValueError("Score manifest mismatch")
        methods[method] = {}
        raw[method] = {}
        for l in LIGHTS:
            for phase in PHASES:
                key = f"{phase}/{l}"
                views = rec["scenes"][phase][l]
                st = {
                    mode: measure(views[mode], "ordinary")
                    for mode in ("visible", "pre", "movie", "still")
                }
                for mode, scores in st.items():
                    scores.update(
                        {"pair_" + k: v for k, v in pair_measures(views[mode]).items()}
                    )
                if phase == "late" and any(
                    views[k] != rec["scenes"]["early"][l][k] for k in ("visible", "pre")
                ):
                    raise ValueError("Phase-independent controls disagree")
                for k in ("balanced", "site"):
                    if not np.allclose(st["pre"][k], 0.5):
                        raise ValueError("Pre-action route leak")
                st["movie_minus_still"] = {
                    k: v.astype(float) - st["still"][k].astype(float)
                    for k, v in st["movie"].items()
                }
                methods[method][key] = {
                    mode: {k: intervals(v) for k, v in row.items()}
                    for mode, row in st.items()
                }
                raw[method][key] = st["movie"]
    deltas = {}
    for pos, neg in (
        ("varied", "early"),
        ("varied", "starting"),
        ("early", "starting"),
    ):
        delta = deltas[f"{pos}_minus_{neg}"] = {}
        for key, stats in raw[pos].items():
            delta[key] = {
                k: intervals(v.astype(float) - raw[neg][key][k].astype(float))
                for k, v in stats.items()
            }
    gates = {}
    coverage = {}
    retention = {}
    for l in LIGHTS:
        for phase in PHASES:
            key = f"{phase}/{l}"
            d = methods["varied"][key]
            gates[key] = dict(
                revealed=min(v[1] for v in d["visible"]["site_by_route"]) > 0.75,
                site=min(v[1] for v in d["movie"]["site_by_route"]) > 0.60,
                incoming=d["movie"]["incoming"][1] > 0.60,
                return_correct=d["movie"]["return_correct"][1] > 0.60,
            )
            gates[key]["return"] = gates[key].pop("return_correct")
        effect = deltas["varied_minus_early"][f"late/{l}"]
        change = deltas["varied_minus_starting"][f"early/{l}"]
        coverage[l] = {
            "return": effect["return_correct"][1] > 0,
            "balanced": effect["balanced"][1] > 0,
        }
        retention[l] = {k: change[k][1] >= -0.05 for k in ("site", "incoming")}
    return dict(
        parent=arm,
        steps=step,
        stamp=stamp,
        by_method=methods,
        contrasts=deltas,
        criteria=gates,
        ordinary_visible_pass=all(all(v.values()) for v in gates.values()),
        mechanism=coverage,
        mechanism_pass=all(all(v.values()) for v in coverage.values()),
        retention=retention,
        early_retention_pass=all(all(v.values()) for v in retention.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("arm", choices=("plain0", "plain1"))
    p.add_argument("step", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    atomic_json(a.out, summarize(a.manifest, a.results, a.arm, a.step))
