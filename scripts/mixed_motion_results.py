"""Apply the original ordinary transfer gate and the newly prespecified trajectory tests."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from direction_pair_results import metrics as pair_metrics
from jepatrain.placement_eval import intervals
from mixed_motion_train import TEST_COUNTS, validate
from parent_crosscheck import sha
from position_direction_results import contrast as crossed_metrics, ROUTES
from site_choice_score import trial_measures


def measure(ds, family):
    d = np.asarray(ds)
    expected_shape = {
        "ordinary": (256, 3, 3),
        "exact": (128, 2, 2),
        "crossed": (128, 6, 2),
    }
    if d.shape != expected_shape[family] or not np.isfinite(d).all():
        raise ValueError((family, d.shape))
    if family == "ordinary":
        stats = trial_measures(d)
        stats["balanced"] = (stats["incoming"] + stats["return_correct"]) / 2
        return stats
    if family == "exact":
        return pair_metrics(d)
    return crossed_metrics(d[:, :, 0] - d[:, :, 1])


def summarize(path, out, arm, k, patch_focus=False):
    m = json.loads(path.read_text())
    validate(m)
    stamp = hashlib.sha256((sha(path) + arm).encode()).hexdigest()
    raw, stats = {}, {}
    if patch_focus:
        complete = json.loads((out / "complete.json").read_text())
        if complete != {"stamp": stamp, "steps": 100000, "parent": arm}:
            raise ValueError("Incomplete two-arm run")
    primary = "located" if patch_focus else "intact"
    control = "permuted" if patch_focus else "shuffled"
    methods = (
        ("original", "uniform", control, primary)
        if patch_focus
        else ("original", control, primary)
    )
    for method in methods:
        name = "original.json" if method == "original" else f"{method}-{k:06d}.json"
        rec = json.loads((out / name).read_text())
        assert rec["stamp"] == stamp
        raw[method] = {}
        stats[method] = {}
        for family in TEST_COUNTS:
            for light in ("lit", "unshadowed"):
                modes = rec["scenes"][family][light]
                st = {mode: measure(ds, family) for mode, ds in modes.items()}
                if family == "ordinary":
                    for key in ("balanced", "site"):
                        assert abs(st["pre"][key].mean() - 0.5) < 1e-7
                elif family == "exact":
                    ds = np.array(modes["still"])
                    assert np.allclose(ds[:, 0], ds[:, 1], rtol=0, atol=2e-7)
                elif family == "crossed":
                    ds = np.array(modes["still"])
                    assert np.allclose(ds[:, 1], ds[:, 2], rtol=0, atol=2e-7)
                st["movie_minus_still"] = {
                    key: v.astype(float) - st["still"][key].astype(float)
                    for key, v in st["movie"].items()
                }
                raw[method][family, light] = st["movie"]
                stats[method][f"{family}/{light}"] = {
                    mode: {key: intervals(v) for key, v in vdict.items()}
                    for mode, vdict in st.items()
                }
    deltas = {}
    for base in methods[:-1]:
        dct = deltas[f"{primary}_minus_{base}"] = {}
        for f, l in raw[primary]:
            dct[f"{f}/{l}"] = {
                m: intervals(v.astype(float) - raw[base][f, l][m].astype(float))
                for m, v in raw[primary][f, l].items()
            }
    criteria = {}
    for light in ("lit", "unshadowed"):
        ordinary = stats[primary][f"ordinary/{light}"]
        om = ordinary["movie"]
        retained = deltas[f"{primary}_minus_original"][f"ordinary/{light}"]
        exact = stats[primary][f"exact/{light}"]
        crossed = stats[primary][f"crossed/{light}"]
        cm = crossed["movie"]
        criteria[light] = dict(
            ordinary_revealed=min(x[1] for x in ordinary["visible"]["site_by_route"])
            > 0.75,
            ordinary_site=min(x[1] for x in om["site_by_route"]) > 0.60,
            ordinary_incoming=om["incoming"][1] > 0.60,
            ordinary_return=om["return_correct"][1] > 0.60,
            ordinary_retention=min(retained["site"][1], retained["incoming"][1])
            > -0.05,
            exact_revealed=min(
                exact["visible"][q][1] for q in ("correct_return", "incoming")
            )
            > 0.75,
            exact_order=exact["movie"]["order"][1] > 0.60,
            exact_incoming=exact["movie"]["incoming"][1] > 0.60,
            exact_return=exact["movie"]["correct_return"][1] > 0.60,
            crossed_revealed=min(crossed["visible"][q + "_accuracy"][1] for q in ROUTES)
            > 0.75,
            crossed_fixed_order=min(cm[q + "_dir_order"][1] for q in ("hopper", "box"))
            > 0.60,
            crossed_incoming=min(cm[q + "_in_accuracy"][1] for q in ("hopper", "box"))
            > 0.60,
            crossed_return=min(cm[q + "_return_accuracy"][1] for q in ("hopper", "box"))
            > 0.60,
            crossed_diagonal=cm["diagonal_order"][1] > 0.60,
        )
        c = criteria[light]
        delta = deltas[f"{primary}_minus_{control}"]
        exact_order_name = (
            "exact_order_vs_permuted" if patch_focus else "exact_vs_shuffled"
        )
        crossed_order_name = (
            "crossed_diagonal_vs_permuted" if patch_focus else "crossed_vs_shuffled"
        )
        c[exact_order_name] = delta[f"exact/{light}"]["order"][1] > 0
        c[crossed_order_name] = delta[f"crossed/{light}"]["diagonal_order"][1] > 0
        if patch_focus:
            paired = deltas["located_minus_permuted"][f"exact/{light}"]
            c["exact_incoming_vs_permuted"] = paired["incoming"][1] > 0
            c["exact_balanced_vs_permuted"] = paired["balanced"][1] > 0
            matched = deltas["located_minus_uniform"][f"ordinary/{light}"]
            c["ordinary_uniform_retention"] = (
                min(matched["site"][1], matched["incoming"][1]) > -0.05
            )
    advantage = (
        ("exact_incoming_vs_permuted", "exact_balanced_vs_permuted")
        if patch_focus
        else ("exact_vs_shuffled", "crossed_vs_shuffled")
    )
    result = dict(
        parent=arm,
        steps=k,
        by_method=stats,
        contrasts=deltas,
        criteria=criteria,
        ordinary_visible_pass=all(
            c[name]
            for c in criteria.values()
            for name in (
                "ordinary_revealed",
                "ordinary_site",
                "ordinary_incoming",
                "ordinary_return",
            )
        ),
        ordinary_retention_pass=all(c["ordinary_retention"] for c in criteria.values()),
        trajectory_generalization_pass=all(
            value
            for c in criteria.values()
            for name, value in c.items()
            if name.startswith(("exact_", "crossed_"))
            and not name.endswith(("_vs_shuffled", "_vs_permuted"))
        ),
        matched_training_advantage_pass=all(
            c[name] for c in criteria.values() for name in advantage
        ),
    )

    if patch_focus:
        result["crossed_location_advantage_pass"] = all(
            c["crossed_diagonal_vs_permuted"] for c in criteria.values()
        )
        result["ordinary_uniform_retention_pass"] = all(
            c["ordinary_uniform_retention"] for c in criteria.values()
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("arm")
    p.add_argument("step", type=int)
    p.add_argument("--patch-focus", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            summarize(a.manifest, a.root, a.arm, a.step, a.patch_focus),
            allow_nan=False,
            indent=1,
        )
    )
