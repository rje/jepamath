"""Whole-layout bootstrap and registered absolute, improvement, retention and spatial tests."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from paired_future_train import atomic_json
from parent_crosscheck import sha
from phase_routing import PHASES, LIGHTS, MODES
from site_choice_score import trial_measures
from spatial_motion import MILESTONES

METHODS = ("located", "varied", "routed", "aligned", "pooled")


def read(p):
    return json.loads(p.read_text())


def bootstrap_weights(n=512):
    rng = np.random.default_rng(111)
    rows = []
    offset = np.arange(200)[:, None] * n
    for _ in range(50):
        draws = rng.integers(n, size=(200, n))
        rows.append(
            np.bincount((offset + draws).ravel(), minlength=200 * n).reshape(200, n)
        )
    return np.concatenate(rows).astype(float) / n


def summarize_metrics(measures, B):
    # Same RNG draws as placement_eval.intervals. Compute all metrics together with layout multiplicities.
    keys = list(measures)
    arrays = [np.asarray(measures[k], dtype=float) for k in keys]
    values = np.concatenate([v.reshape(len(v), -1) for v in arrays], axis=1)
    bounds = np.stack(
        [values.mean(0), *np.percentile(B @ values, (2.5, 97.5), axis=0)], axis=-1
    )
    out = {}
    i = 0
    for k, v in zip(keys, arrays):
        n = v.reshape(len(v), -1).shape[1]
        out[k] = bounds[i : i + n].reshape(*v.shape[1:], 3).tolist()
        i += n
    return out


def measure(matrix):
    d = np.asarray(matrix)
    if d.shape != (512, 3, 3) or not np.isfinite(d).all():
        raise ValueError("Invalid confirmation matrix")
    m = trial_measures(d)
    m["balanced"] = (m["incoming"] + m["return_correct"]) / 2
    return m


def summarize(r, arm, step, B, complete=True):
    out = r / f"s{arm[-1]}"
    results = out / "results"
    mp = r / "payload/manifest.json"
    ms = sha(mp)
    stamp = hashlib.sha256((ms + arm).encode()).hexdigest()
    if complete and read(results / "complete.json") != dict(
        stamp=stamp, parent=arm, steps=100000
    ):
        raise ValueError("Incomplete final study")
    data = {}
    by = {k: {} for k in METHODS}
    paired = {}
    criteria = {}
    retention = {}
    incoming_repair = {}
    spatial_advantage = {}
    counts = read(results / "moving-counts.json")
    if counts["stamp"] != stamp:
        raise ValueError("Invalid routing record")
    for name in METHODS:
        frozen = name in ("located", "varied", "routed")
        path = results / (name + ".json" if frozen else f"{name}-{step:06d}.json")
        rec = read(path)
        if (rec["stamp"], rec["parent"], rec["treatment"], rec["step"]) != (
            stamp,
            arm,
            name,
            100000 if frozen else step,
        ):
            raise ValueError("Scored checkpoint identity")
        data[name] = rec["scenes"]
    for ph in PHASES:
        for l in LIGHTS:
            key = ph + "/" + l
            stats = {}
            paired[key] = {}
            for name in METHODS:
                raw = data[name][ph][l]
                stats[name] = {mode: measure(raw[mode]) for mode in ("visible", *MODES)}
                by[name][key] = {
                    mode: summarize_metrics(s, B) for mode, s in stats[name].items()
                }
                pre = stats[name]["pre"]
                if not (
                    np.allclose(pre["balanced"], 0.5) and np.allclose(pre["site"], 0.5)
                ):
                    raise ValueError(
                        "Unexpected route information in pre-action history"
                    )
                if not np.array_equal(
                    raw["visible"], data["located"]["early"][l]["visible"]
                ):
                    raise ValueError("Native revealed score changed")
                if name in ("aligned", "pooled"):
                    for mode in MODES:
                        if (
                            not any(counts["test"][ph][l][mode])
                            and raw[mode] != data["routed"][ph][l][mode]
                        ):
                            raise ValueError("Corrected a stationary observation")
                by[name][key]["movie_minus_still"] = summarize_metrics(
                    {
                        k: v.astype(float) - stats[name]["still"][k].astype(float)
                        for k, v in stats[name]["movie"].items()
                    },
                    B,
                )
            comparisons = [
                (a, b)
                for a in ("aligned", "pooled")
                for b in ("located", "varied", "routed")
            ] + [("aligned", "pooled")]
            for a, b in comparisons:
                paired[key][a + "_minus_" + b] = summarize_metrics(
                    {
                        k: v.astype(float) - stats[b]["movie"][k].astype(float)
                        for k, v in stats[a]["movie"].items()
                    },
                    B,
                )
            s = by["aligned"][key]
            criteria[key] = dict(
                revealed=min(v[1] for v in s["visible"]["site_by_route"]) > 0.75,
                site=min(v[1] for v in s["movie"]["site_by_route"]) > 0.60,
                incoming=s["movie"]["incoming"][1] > 0.60,
                **{"return": s["movie"]["return_correct"][1] > 0.60},
            )
            retention[key] = paired[key]["aligned_minus_routed"]["balanced"][1] >= -0.05
            if ph == "early":
                gain = paired[key]["aligned_minus_located"]["incoming"]
                incoming_repair[l] = gain[0] >= 0.05 and gain[1] > 0
                spatial_advantage[l] = (
                    paired[key]["aligned_minus_pooled"]["balanced"][1] > 0
                )
    visible = all(all(v.values()) for v in criteria.values())
    repair = (
        visible
        and all(retention.values())
        and (arm == "plain0" or all(incoming_repair.values()))
    )
    return dict(
        parent=arm,
        steps=step,
        stamp=stamp,
        by_method=by,
        paired=paired,
        criteria=criteria,
        ordinary_visible_pass=visible,
        retention=retention,
        incoming_repair=incoming_repair,
        spatial_advantage=spatial_advantage,
        repair_pass=repair,
        route_counts=counts,
    )


def main(r, arm):
    import torch

    B = bootstrap_weights()
    out = r / f"s{arm[-1]}"
    files = out / "results"
    for k in MILESTONES:
        report = summarize(r, arm, k, B)
        a = out / f"analysis-{k}.json"
        atomic_json(a, report)
        for meth in ("aligned", "pooled"):
            h = torch.load(
                files / f"head-{meth}-{k:06d}.pt", map_location="cpu", weights_only=True
            )
            if (h["stamp"], h["step"], h["method"]) != (report["stamp"], k, meth):
                raise ValueError("Incorrect correction identity")
    frozen = {k: sha(files / f"{k}.json") for k in ("located", "varied", "routed")}
    paths = dict(
        manifest=r / "payload/manifest.json",
        head=files / "head-aligned-100000.pt",
        scores=files / "aligned-100000.json",
        analysis=out / "analysis-100000.json",
        complete=files / "complete.json",
    )
    atomic_json(
        out / "aligned-100000-provenance.json",
        dict(
            parent=arm,
            step=100000,
            treatment="aligned",
            sha256={k: sha(p) for k, p in paths.items()},
            frozen=frozen,
            route_counts_sha256=sha(files / "moving-counts.json"),
        ),
    )
    print(
        arm,
        "repair",
        report["repair_pass"],
        "absolute",
        report["ordinary_visible_pass"],
        "early additions",
        report["incoming_repair"],
        "spatial",
        report["spatial_advantage"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm")
    a = p.parse_args()
    main(a.root, a.arm)
