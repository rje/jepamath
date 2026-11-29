"""Verify querywise selection and compute frozen, paired whole-layout uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np
from jepatrain.placement_eval import intervals
from mixed_motion_results import measure
from paired_future_train import atomic_json
from parent_crosscheck import sha
from phase_routing import LIGHTS, METHODS, MODES, PHASES


def summarize(root, arm):
    path = root / "payload/manifest.json"
    raw_path = root / f"results/{arm}.json"
    s = sha(path)
    rec = json.loads(raw_path.read_text())
    done = root / "results/complete.json"
    if (
        json.loads(done.read_text())
        != dict(stamp=s, parents=["plain0", "plain1"], layouts=256, step=100000)
        or rec["parent"] != arm
        or rec["stamp"] != s
    ):
        raise ValueError("Unfinished or mismatched endpoint")
    by = {k: {} for k in METHODS}
    counts = {}
    criteria = {}
    delta = {}
    for p in PHASES:
        for light in LIGHTS:
            key = p + "/" + light
            stats = {}
            for name in METHODS:
                raw = rec["scenes"][name][p][light]
                stats[name] = {
                    mode: measure(raw[mode], "ordinary") for mode in ("visible", *MODES)
                }
                ctl = stats[name]["pre"]
                if not np.allclose(ctl["site"], 0.5) or not np.allclose(
                    ctl["balanced"], 0.5
                ):
                    raise ValueError("Pre-action leak")
                by[name][key] = {
                    mode: {k: intervals(v) for k, v in m.items()}
                    for mode, m in stats[name].items()
                }
                by[name][key]["movie_minus_still"] = {
                    k: intervals(
                        v.astype(float) - stats[name]["still"][k].astype(float)
                    )
                    for k, v in stats[name]["movie"].items()
                }
            counts[key] = {}
            phases = rec["scenes"]
            for mode in MODES:
                flag = np.asarray(rec["routes"][p][light][mode])
                if (
                    flag.dtype != np.bool_
                    or flag.shape != (256, 3)
                    or (mode == "still" and flag.any())
                ):
                    raise ValueError("Invalid selection flags")
                counts[key][mode] = dict(
                    located=flag.sum(axis=0).tolist(),
                    varied=(~flag).sum(axis=0).tolist(),
                )
                expected = np.where(
                    flag[:, :, None],
                    phases["located"][p][light][mode],
                    phases["varied"][p][light][mode],
                )
                if not np.array_equal(expected, phases["routed"][p][light][mode]):
                    raise ValueError("Routed output disagrees with its selected expert")
            for name in ("varied", "routed"):
                if not np.array_equal(
                    phases[name][p][light]["visible"],
                    phases["located"]["early"][light]["visible"],
                ):
                    raise ValueError("Revealed native baseline changed")
            d = by["routed"][key]
            criteria[key] = dict(
                revealed=min(v[1] for v in d["visible"]["site_by_route"]) > 0.75,
                site=min(v[1] for v in d["movie"]["site_by_route"]) > 0.60,
                incoming=d["movie"]["incoming"][1] > 0.60,
                **{"return": d["movie"]["return_correct"][1] > 0.60},
            )
            delta[key] = {}
            for other in ("located", "varied"):
                delta[key]["routed_minus_" + other] = {
                    mode: {
                        k: intervals(
                            v.astype(float) - stats[other][mode][k].astype(float)
                        )
                        for k, v in stats["routed"][mode].items()
                    }
                    for mode in ("movie", "still", "pre")
                }
    summary = dict(
        parent=arm,
        steps=100000,
        stamp=s,
        by_method=by,
        criteria=criteria,
        ordinary_visible_pass=all(all(v.values()) for v in criteria.values()),
        paired=delta,
        route_counts=counts,
    )
    out = root / f"analysis-{arm}.json"
    atomic_json(out, summary)
    cert = dict(
        parent=arm,
        step=100000,
        treatment="routed",
        sha256=dict(
            manifest=s, scores=sha(raw_path), complete=sha(done), analysis=sha(out)
        ),
    )
    atomic_json(root / f"{arm}-100000-provenance.json", cert)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    r = p.parse_args().root
    for arm in ("plain0", "plain1"):
        scores = summarize(r, arm)
        print(arm, scores["ordinary_visible_pass"], scores["criteria"], flush=True)
