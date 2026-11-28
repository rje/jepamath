"""Compare frozen parents within each original panel and reproduce their original scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from jepatrain.placement_eval import intervals
from site_choice_score import trial_measures, wins


def measures(d):
    result = trial_measures(d)
    result = {k: result[k] for k in ("site", "incoming", "return_correct")}
    result["balanced_presence"] = (result["incoming"] + result["return_correct"]) / 2
    return result


def choices(d):
    return np.stack(
        [
            wins(d[:, 1, 2] - d[:, 1, 1]),
            wins(d[:, 2, 1] - d[:, 2, 2]),
            wins(d[:, 1, 0] - d[:, 1, 1]),
            wins(d[:, 2, 0] - d[:, 2, 2]),
            wins(d[:, 0, 1] - d[:, 0, 0]),
            wins(d[:, 0, 2] - d[:, 0, 0]),
        ],
        axis=1,
    )


def analyze(manifest_file, results, originals):
    rows = json.loads(manifest_file.read_text())["rows"]
    stamp = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    assert json.loads((results / "complete.json").read_text()) == dict(
        stamp=stamp, rows=512
    )
    by_model = {}
    diagonal = {}
    comparisons = {}
    for i, path in enumerate(originals):
        arm = f"plain{i}"
        orig = json.loads(path.read_text())
        assert (
            orig["stamp"]
            == json.loads(manifest_file.read_text())["heads"][arm]["stamp"]
        )
        scores = []
        for begin in range(0, 512, 16):
            block = json.loads((results / f"{arm}-{begin:03}.json").read_text())
            assert block["stamp"] == stamp and len(block["rows"]) == 16
            scores.extend(block["rows"])
        assert [r["seed"] for r in scores] == [r["seed"] for r in rows]
        for panel in (0, 1):
            idx = [n for n, row in enumerate(rows) if row["panel"] == panel]
            assert len(idx) == 256
            for light in ("lit", "unshadowed"):
                stages = {}
                for stage in ("movie", "still"):
                    d = np.array([scores[n][light][stage] for n in idx])
                    assert d.shape == (256, 3, 3) and np.isfinite(d).all()
                    stages[stage] = measures(d)
                    if panel == i:
                        old = np.asarray(orig["scenes"][light][stage])
                        a, b = choices(old), choices(d)
                        diagonal[f"{arm}/{light}/{stage}"] = dict(
                            max_abs_distance=float(np.max(np.abs(old - d))),
                            changed_choices=int(np.sum(a != b)),
                            choice_count=a.size,
                            changed_by_comparison=(a != b).sum(axis=0).tolist(),
                        )
                stages["movie_minus_still"] = {
                    k: stages["movie"][k] - stages["still"][k] for k in stages["movie"]
                }
                by_model[arm, panel, light] = stages
    for (arm, panel, light), stages in by_model.items():
        comparisons[f"{arm}/panel{panel}/{light}"] = {
            s: {k: intervals(v) for k, v in metrics.items()}
            for s, metrics in stages.items()
        }
        if arm == "plain0":
            other = by_model["plain1", panel, light]
            comparisons[f"plain0_minus_plain1/panel{panel}/{light}"] = {
                s: {k: intervals(v - other[s][k]) for k, v in metrics.items()}
                for s, metrics in stages.items()
            }
    return dict(diagonal=diagonal, comparisons=comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("originals", nargs=2, type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            analyze(args.manifest, args.results, args.originals),
            allow_nan=False,
            indent=1,
        )
    )
