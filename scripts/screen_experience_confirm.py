"""Score an eligible 75M confirmation, using one frozen moving head and each matched resting head."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from jepatrain.placement_eval import intervals
from mixed_motion_train import MotionForecast
from paired_future_train import atomic_json
from parent_crosscheck import sha
from phase_routing import restore
from screen_experience import encode, load_models, read, scores
from site_choice_score import trial_measures

METHODS = ("starting", "permuted", "intact")


def summarize(rows):
    stats = {}
    raw = {}
    for method in METHODS:
        stats[method] = {}
        raw[method] = {}
        for view in ("open", "hidden"):
            block = {}
            measures = {}
            for stage in rows[0][view][method]:
                d = np.asarray([r[view][method][stage] for r in rows])
                if d.shape != (256, 3, 3) or not np.isfinite(d).all():
                    raise ValueError("Incomplete screened distances")
                v = trial_measures(d)
                v["balanced"] = (v["incoming"] + v["return_correct"]) / 2
                measures[stage] = v
                block[stage] = {k: intervals(x) for k, x in v.items()}
            raw[method][view] = measures
            if view == "hidden" and any(
                not np.allclose(measures["still_late"][k], 0.5)
                for k in ("site", "balanced")
            ):
                raise ValueError("Opaque static suffix leaked")
            block["late_movie_minus_still"] = {
                k: intervals(v.astype(float) - measures["still_late"][k].astype(float))
                for k, v in measures["late"].items()
            }
            stats[method][view] = block
    differences = {}
    for a, b in (
        ("intact", "permuted"),
        ("intact", "starting"),
        ("permuted", "starting"),
    ):
        differences[f"{a}_minus_{b}"] = {
            view: {
                stage: {
                    k: intervals(x.astype(float) - raw[b][view][stage][k].astype(float))
                    for k, x in v.items()
                }
                for stage, v in ds.items()
            }
            for view, ds in raw[a].items()
        }
    v = stats["intact"]["hidden"]
    gates = {
        "revealed_site": min(x[1] for x in v["visible"]["site_by_route"]) > 0.75,
        "late_incoming": v["late"]["incoming"][1] > 0.60,
        "late_return": v["late"]["return_correct"][1] > 0.60,
        "late_balanced_movie_minus_static": v["late_movie_minus_still"]["balanced"][1]
        >= 0.10,
    }
    routing = {
        view: {
            k: np.mean([r[view]["routes"][k] for r in rows], axis=0).tolist()
            for k in rows[0][view]["routes"]
        }
        for view in ("open", "hidden")
    }
    return dict(
        by_method=stats,
        contrasts=differences,
        criteria=gates,
        absolute_pass=all(gates.values()),
        routing=routing,
        correspondence_pass=differences["intact_minus_permuted"]["hidden"]["late"][
            "balanced"
        ][1]
        > 0,
    )


def run(held, bound, refs, out):
    manifest = held / "manifest.json"
    wm = bound / "weights.json"
    m = read(wm)
    rows = read(manifest)["rows"]
    if (
        m["held_manifest"] != sha(manifest)
        or m["ordinary_passes"] != {"plain0": True, "plain1": True}
        or len(rows) != 256
        or len({r["seed"] for r in rows}) != 256
        or any(r["seed"] // 1_000_000 != 75 for r in rows)
    ):
        raise ValueError("Screen release or reserved identity")
    stamp = hashlib.sha256((sha(manifest) + sha(wm)).encode()).hexdigest()
    answer = {}
    for i, arm in enumerate(("plain0", "plain1")):
        models, anchor, located, start = load_models(bound, refs, m, arm)
        heads = {"starting": start}
        for name in ("permuted", "intact"):
            heads[name] = restore(
                MotionForecast(anchor.dim, anchor),
                bound / f"{arm}-{name}.pt",
                m[name][arm],
            )
        scored = []
        for at in range(0, 256, 16):
            f = out / f"{arm}-{at:03}.json"
            subset = rows[at : at + 16]
            if f.exists():
                rec = read(f)
                if rec["stamp"] != stamp or [r["seed"] for r in rec["rows"]] != [
                    r["seed"] for r in subset
                ]:
                    raise ValueError("Screen resume mismatch")
            else:
                part = []
                for row in subset:
                    source = held / "confirm" / row["file"]
                    if sha(source) != row["sha256"]:
                        raise ValueError("Reserved input hash")
                    item = {"seed": row["seed"]}
                    with np.load(source) as z:
                        for view in ("open", "hidden"):
                            d = encode(
                                z, view, models, anchor, covered=view == "hidden"
                            )
                            precision = torch.get_float32_matmul_precision()
                            try:
                                torch.set_float32_matmul_precision("high")
                                item[view] = {
                                    k: scores(d, located, v) for k, v in heads.items()
                                }
                            finally:
                                torch.set_float32_matmul_precision(precision)
                            item[view]["routes"] = {
                                k: v[2].tolist() for k, v in d["features"].items()
                            }
                    part.append(item)
                rec = dict(stamp=stamp, rows=part)
                atomic_json(f, rec)
            scored += rec["rows"]
            print("scenes_done", i * 256 + len(scored), flush=True)
        answer[arm] = summarize(scored)
        atomic_json(out / f"{arm}-summary.json", dict(stamp=stamp, results=answer[arm]))
    atomic_json(
        out / "screened.json",
        dict(
            stamp=stamp,
            arms=answer,
            both_absolute=all(v["absolute_pass"] for v in answer.values()),
            both_correspondence=all(v["correspondence_pass"] for v in answer.values()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("held", "bound", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.held, a.bound, a.refs, a.out)
