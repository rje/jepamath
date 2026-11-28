"""Scene-paired native forecasts and matched objective contrasts for a frozen-encoder intervention."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from jepatrain.placement_eval import intervals
from site_choice_score import trial_measures


def evaluate(data, root, step, arms=("regression", "contrast")):
    baseline, intervention = arms
    manifest = data / "manifest.json"
    stamp = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rows = [r for r in json.loads(manifest.read_text())["rows"] if r["split"] == "test"]
    n_test = len(rows)
    if n_test not in (128, 256) or len({r["seed"] for r in rows}) != n_test:
        raise ValueError("invalid test inventory")
    stages = {}
    hits = {}
    records = {}
    for name in ("untouched", baseline, intervention):
        f = "untouched.json" if name == "untouched" else f"{name}-{step:06}.json"
        rec = json.loads((root / f).read_text())
        if rec["stamp"] != stamp:
            raise ValueError("dataset mismatch")
        records[name] = rec
        hits[name] = {}
        for lighting, st in rec["scenes"].items():
            raw = {}
            for k, ds in st.items():
                d = np.asarray(ds)
                if d.shape != (n_test, 3, 3) or not np.isfinite(d).all():
                    raise ValueError("invalid test results")
                h = trial_measures(d)
                h["balanced_presence"] = (h["return_correct"] + h["incoming"]) / 2
                margins = np.stack([d[:, i, 0] - d[:, i, i] for i in (1, 2)], axis=1)
                h["incoming_by_site"] = (margins > 1e-12) + 0.5 * (
                    np.abs(margins) <= 1e-12
                )
                raw[k] = h
            hits[name][lighting] = raw

            def summary(stage):
                return {k: intervals(v) for k, v in raw[stage].items()}

            s = {k: summary(k) for k in raw}
            s["movie_minus_still"] = {
                k: intervals(raw["movie"][k] - raw["still"][k])
                for k in ("site", "incoming", "return_correct", "balanced_presence")
            }
            visible = min(x[1] for x in s["visible"]["site_by_route"]) > 0.75
            if (
                abs(s["preaction"]["site"][0] - 0.5) > 1e-8
                or abs(s["preaction"]["balanced_presence"][0] - 0.5) > 1e-8
            ):
                raise ValueError("pre-action queries supply spurious route information")
            m = s["movie"]
            s["passes"] = (
                visible
                and min(
                    m["incoming"][1],
                    m["return_correct"][1],
                    *(x[1] for x in m["site_by_route"]),
                )
                > 0.60
            )
            s["by_start_and_side"] = {}
            for start in (1, 2):
                for side in ("left", "right"):
                    mask = np.array(
                        [r["start"] == start and r["hopper"] == side for r in rows]
                    )
                    if mask.sum() != n_test // 4:
                        raise ValueError("unbalanced test cell")
                    s["by_start_and_side"][f"{start}_{side}"] = {
                        k: intervals(raw["movie"][k][mask])
                        for k in ("site", "incoming", "return_correct")
                    }
            stages.setdefault(name, {})[lighting] = s
    contrasts = {}
    for a, b in (
        (intervention, baseline),
        (baseline, "untouched"),
        (intervention, "untouched"),
    ):
        contrasts[a + "_minus_" + b] = {
            light: {
                k: intervals(hits[a][light]["movie"][k] - hits[b][light]["movie"][k])
                for k in (
                    "site",
                    "incoming",
                    "return_correct",
                    "balanced_presence",
                    "ordering",
                )
            }
            for light in ("lit", "unshadowed")
        }
    advances = all(
        stages[intervention][l]["passes"]
        and min(
            contrasts[intervention + "_minus_" + baseline][l][k][1]
            for k in ("site", "balanced_presence")
        )
        > 0
        for l in ("lit", "unshadowed")
    )
    if intervention == "expanded":
        # Site choice already passed in the preceding study. Protect it while testing occupancy.
        gains = contrasts["expanded_minus_small"]
        advances = all(
            stages[intervention][l]["passes"]
            and gains[l]["incoming"][1] > 0
            and gains[l]["site"][1] > -0.05
            for l in ("lit", "unshadowed")
        )
    return dict(
        steps=step,
        by_model=stages,
        contrasts=contrasts,
        advance=advances,
        **(
            {"advance_contrast": advances}
            if intervention == "contrast"
            else {f"advance_{intervention}": advances}
        ),
        fit_rank={k: r.get("fit_win") for k, r in records.items() if "fit_win" in r},
        exact_test={
            k: r["exact_test"] for k, r in records.items() if "exact_test" in r
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("step", type=int)
    ap.add_argument("--arms", nargs=2, default=("regression", "contrast"))
    a = ap.parse_args()
    print(
        json.dumps(
            evaluate(a.data, a.results, a.step, a.arms), indent=1, allow_nan=False
        )
    )
