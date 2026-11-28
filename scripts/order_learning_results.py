"""Scene-paired native retrieval and retention after paired future learning."""

import argparse
import json
from pathlib import Path

import numpy as np
from direction_pair_results import metrics
from jepatrain.placement_eval import intervals
from parent_crosscheck import sha
from site_choice_score import trial_measures


def summarize(manifest, results):
    stamp = sha(manifest)
    if json.loads((results / "complete.json").read_text()) != {
        "stamp": stamp,
        "scenes": 448,
    }:
        raise ValueError("completion mismatch")
    ids = [
        r["seed"] for r in json.loads(manifest.read_text())["rows"] if r["set"] != "fit"
    ]
    summary = {}
    for parent in ("plain0", "plain1"):
        obj = json.loads((results / f"{parent}.json").read_text())
        if obj["stamp"] != stamp or [r["seed"] for r in obj["rows"]] != ids:
            raise ValueError("scene order")
        for split in ("test", "ordinary"):
            rows = [r for r in obj["rows"] if r["split"] == split]
            n = 2 if split == "test" else 3
            for light in ("lit", "unshadowed"):
                for mode in ("movie", "still"):
                    by_arm = {}
                    for arm in (
                        "original",
                        "paired",
                        "shuffled",
                        "paired_retain",
                        "shuffled_retain",
                    ):
                        d = np.array([r[light][mode][arm] for r in rows])
                        if d.shape != (96, n, n) or not np.isfinite(d).all():
                            raise ValueError("invalid dimensions or distances")
                        if n == 2:
                            v = metrics(d)
                            if mode == "still" and (
                                not np.allclose(d[:, 0], d[:, 1], rtol=0, atol=1e-7)
                                or not np.allclose(v["balanced"], 0.5)
                            ):
                                raise ValueError("static tie failure")
                            by_arm[arm] = {
                                k: v[k]
                                for k in (
                                    "order",
                                    "balanced",
                                    "incoming",
                                    "correct_return",
                                    "separation",
                                )
                            }
                        else:
                            v = trial_measures(d)
                            by_arm[arm] = dict(
                                site=v["site"],
                                balanced=(v["incoming"] + v["return_correct"]) / 2,
                                incoming=v["incoming"],
                                correct_return=v["return_correct"],
                            )
                    for arm, v in by_arm.items():
                        summary[f"{parent}/{split}/{light}/{mode}/{arm}"] = {
                            k: intervals(a) for k, a in v.items()
                        }
                    for arm, ref in (
                        ("paired", "shuffled"),
                        ("paired", "original"),
                        ("paired_retain", "shuffled_retain"),
                        ("paired_retain", "original"),
                        ("paired_retain", "paired"),
                    ):
                        summary[
                            f"{parent}/{split}/{light}/{mode}/{arm}_minus_{ref}"
                        ] = {
                            k: intervals(v - by_arm[ref][k])
                            for k, v in by_arm[arm].items()
                        }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    print(json.dumps(summarize(a.manifest, a.results), allow_nan=False, indent=1))
