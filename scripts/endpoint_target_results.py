"""Layout-paired evidence for actual versus independent future candidates."""

import argparse
import json
from pathlib import Path

import numpy as np

from direction_pair_results import metrics
from jepatrain.placement_eval import intervals
from parent_crosscheck import sha
from site_choice_score import trial_measures


PAIRS = {
    "ordinary": {"ordinary_A": (0, 1, 0, 1), "ordinary_B": (0, 2, 0, 2)},
    "exact": {"exact": (0, 1, 0, 1)},
    "crossed": {
        "crossed_hopper": (0, 1, 0, 1),
        "crossed_box": (2, 3, 0, 1),
        "crossed_same_cutoff": (2, 1, 0, 1),
        "crossed_straight": (4, 5, 0, 1),
    },
}
KEYS = ("correct_return", "incoming", "balanced", "order")


def measurements(d, family, kind):
    n, nq, nc = d.shape
    counts = {"ordinary": (256, 3, 3), "exact": (128, 2, 2), "crossed": (128, 6, 2)}
    expected = counts[family]
    if (n, nq) != expected[:2] or nc != (nq if kind == "actual" else expected[2]):
        raise ValueError((family, kind, d.shape))
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite distances")
    out = {}
    for pair, (ret, add, ret_bank, add_bank) in PAIRS[family].items():
        cols = [ret, add] if kind == "actual" else [ret_bank, add_bank]
        scores = metrics(d[:, [ret, add]][:, :, cols])
        out[pair] = {k: scores[k] for k in KEYS}
    if family == "ordinary":
        s = trial_measures(d)
        out["ordinary_pooled"] = {
            k: s[k] for k in ("site", "incoming", "return_correct", "ordering")
        }
        out["ordinary_pooled"]["balanced"] = (s["incoming"] + s["return_correct"]) / 2
    return out


def difference(a, b):
    return {p: {k: v - b[p][k] for k, v in vals.items()} for p, vals in a.items()}


def estimate(ms):
    out = {}
    for pair, row in ms.items():
        out[pair] = dict(zip(row, intervals(np.column_stack(list(row.values())))))
    return out


def summarize(manifest, out, previous):
    m = json.loads(manifest.read_text())
    rows = m["rows"]
    stamp = sha(manifest)
    assert json.loads((out / "complete.json").read_text()) == dict(
        stamp=stamp, rows=len(rows)
    )
    final, checks, gate = {}, {}, {}
    for i, arm in enumerate(("plain0", "plain1")):
        data = []
        for start in range(0, len(rows), 16):
            part = json.loads((out / f"{arm}-{start:03}.json").read_text())
            assert part["stamp"] == stamp
            data.extend(part["rows"])
        assert [r["seed"] for r in data] == [r["seed"] for r in rows]
        checks[arm] = {"max_distance_error": 0.0, "max_accuracy_difference": 0.0}
        for name in ("original", "intact", "shuffled"):
            f = "original.json" if name == "original" else f"{name}-100000.json"
            prior = json.loads((previous / f"s{i}/results" / f).read_text())["scenes"]
            for fam in PAIRS:
                family = [r for r in data if r["family"] == fam]
                for light in ("lit", "unshadowed"):
                    modes = {}
                    summary = final[f"{arm}/{name}/{fam}/{light}"] = {}
                    for mode in ("visible", "movie", "still"):
                        vectors = modes[mode] = {}
                        for kind in ("actual", "jittered"):
                            d = np.asarray([r[light][name][mode][kind] for r in family])
                            if kind == "jittered":
                                ref = np.array(prior[fam][light][mode])
                                error = float(np.max(abs(ref - d)))
                                qc = checks[arm]
                                qc["max_distance_error"] = max(
                                    qc["max_distance_error"], error
                                )
                                reference_measures = measurements(ref, fam, kind)
                                replayed = measurements(d, fam, kind)
                                rate_error = max(
                                    abs(
                                        float(
                                            a.mean() - reference_measures[p][k].mean()
                                        )
                                    )
                                    for p, group in replayed.items()
                                    for k, a in group.items()
                                )
                                qc["max_accuracy_difference"] = max(
                                    qc["max_accuracy_difference"], rate_error
                                )
                                # The same weights can be evaluated on different GPU architectures.
                                if error > 0.001 or rate_error > 0.02:
                                    raise ValueError(
                                        (
                                            "jittered replay mismatch",
                                            arm,
                                            name,
                                            fam,
                                            error,
                                        )
                                    )
                            if mode == "visible" and kind == "actual":
                                assert np.all(d.diagonal(axis1=1, axis2=2) == 0)
                            if mode == "still" and fam != "ordinary":
                                a, b = (0, 1) if fam == "exact" else (1, 2)
                                assert np.allclose(d[:, a], d[:, b], rtol=0, atol=2e-7)
                            vectors[kind] = measurements(d, fam, kind)
                        vectors["actual_minus_jittered"] = difference(
                            vectors["actual"], vectors["jittered"]
                        )
                        if fam == "exact":
                            # Use the same one-of-four index for both candidate classes.
                            single = np.array(
                                [
                                    r[light][name][mode]["individual_jitters"]
                                    for r in family
                                ]
                            )
                            assert single.shape == (len(family), 2, 2, 4)
                            assert np.allclose(single.mean(-1), d, rtol=0, atol=2e-7)
                            reps = [metrics(single[..., j]) for j in range(4)]
                            one = {
                                "exact": {
                                    k: np.mean([v[k] for v in reps], axis=0)
                                    for k in KEYS
                                }
                            }
                            vectors["single_jitter"] = one
                            vectors["actual_minus_single_jitter"] = difference(
                                vectors["actual"], one
                            )
                        summary[mode] = {k: estimate(v) for k, v in vectors.items()}
                    summary["movie_minus_still"] = {
                        kind: estimate(
                            difference(modes["movie"][kind], modes["still"][kind])
                        )
                        for kind in ("actual", "jittered")
                    }
                    if name == "intact" and fam == "exact":
                        movie = summary["movie"]
                        gate[f"{arm}/{light}"] = {
                            "comparator_effect": movie["actual_minus_jittered"][
                                "exact"
                            ]["incoming"][1]
                            > 0.10,
                            "actual_target_transfer": all(
                                movie["actual"]["exact"][k][1] > 0.60
                                for k in ("incoming", "correct_return", "order")
                            ),
                        }
    return dict(
        results=final,
        jittered_replay_checks=checks,
        criteria=gate,
        comparator_effect_pass=all(v["comparator_effect"] for v in gate.values()),
        actual_target_transfer_pass=all(
            v["actual_target_transfer"] for v in gate.values()
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "out", "previous"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(
        json.dumps(summarize(a.manifest, a.out, a.previous), allow_nan=False, indent=1)
    )
