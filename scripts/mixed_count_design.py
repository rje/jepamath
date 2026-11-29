"""Freeze a mixed-count evaluation using simulator and pixel controls only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from c6_score import mask_hopper
from c9_score import _r
from c10_items import HISTORIES, name
from c10_score import scene_info
from hidden_count_followup import save
from mixed_count_items import BEHAVIOR

READERS = ("start", "route", "radius_sum", "area", "volume", "relative_area", "last_frame")
CONFLICTS = ("same_route", "route_opposed", "start_opposed", "size_opposed", "relative_area_opposed")
NAMES = [name(n, r) for n, r in HISTORIES]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(rec, frames, box, hopper, ring):
    info = scene_info(rec)
    pixel_region = box.repeat(8, axis=0).repeat(8, axis=1).astype(bool)
    masked_last = mask_hopper(frames[:, [0, rec["ctx"] - 1]], hopper, ring, 2)[:, -1]
    for i, n in enumerate(rec["names"]):
        m = info[n]
        ep = rec["episodes"][n]
        objects = {o["id"]: o for o in ep["objects"]}
        area = {k: np.pi * _r(o) ** 2 for k, o in objects.items()}
        amount = sum(area[k] for k, o in objects.items() if o["start_region"] == "box")
        moves = rec["transfers"][n]
        for t in moves:
            amount += ((t["region_after"] == "box") - (t["region_before"] == "box")) * area[t["object"]]
        if not np.isclose(amount, m["area"]) or m["final"] != rec["meta"][n]["final"]:
            raise ValueError(f"invalid state {rec['seed']} {n}")
        m.update(
            start=m["n0"],
            route_name=m["route"],
            route=m["net"],
            relative_area=amount / area[moves[0]["object"]],
            last_frame=float(masked_last[i, pixel_region].mean()),
        )
    return info


def behavior_validity(rec, info, frames, box):
    names = [name(n, r) for n, r in BEHAVIOR]

    def data(v, n):
        return info[v + "/" + n]

    volumes = [data(v, n)["volume"] for v in ("seen", "candidate") for n in names]
    controlled = "area" if rec["seed"] % 2 == 0 else "radius_sum"
    scalar = [data(v, n)[controlled] for v in ("seen", "candidate") for n in names]
    if np.ptp(volumes) > 1e-12 or np.ptp(scalar) > 1e-12:
        raise ValueError(f"failed physical scalar match in scene {rec['seed']}")
    pixel_region = box.repeat(8, 0).repeat(8, 1).astype(bool)
    start = rec["ctx"] + 4 * rec["first_post_slot"]
    changed = []
    for n in names:
        i, j = [rec["names"].index(v + "/" + n) for v in ("seen", "candidate")]
        diff = (frames[i, start:] != frames[j, start:]).any(-1).any(0)
        changed.append(int((diff & pixel_region).sum()))
    return dict(matched=controlled, changed_pixels=changed)


def credit(d):
    d = np.asarray(d)
    return (d > 1e-12).astype(float) + 0.5 * (np.abs(d) <= 1e-12)


def candidates(info):
    edges = []
    for high in NAMES:
        a = info[high]
        for low in NAMES:
            b = info[low]
            if a["final"] <= b["final"]:
                continue
            signs = credit([a[k] - b[k] for k in READERS])
            conditions = (
                a["route_name"] == b["route_name"],
                a["route"] < b["route"],
                a["start"] < b["start"],
                all(a[k] < b[k] for k in ("radius_sum", "area", "volume")),
                a["relative_area"] < b["relative_area"],
            )
            edges.append(
                dict(
                    high=high,
                    low=low,
                    votes=signs.tolist(),
                    conflicts=[k for k, yes in zip(CONFLICTS, conditions) if yes],
                )
            )
    return edges


def scene_bootstrap(values, shapes, draws=10000):
    """Same deterministic, stratified scene resamples for all columns and comparisons."""
    values = np.asarray(values, dtype=float)
    shapes = np.asarray(shapes)
    rng = np.random.default_rng(111)
    groups = [np.flatnonzero(shapes == s) for s in np.unique(shapes)]
    samples = []
    for start in range(0, draws, 200):
        count = min(200, draws - start)
        idx = np.concatenate([rng.choice(g, (count, len(g))) for g in groups], axis=1)
        samples.extend(np.nanmean(values[idx], axis=1))
    return np.asarray(samples)


def intervals(values, shapes):
    return np.stack(
        [np.nanmean(values, axis=0), *np.percentile(scene_bootstrap(values, shapes), [2.5, 97.5], axis=0)],
        axis=-1,
    )


def balanced_edges(scenes):
    # Only start-vs-route conflicts can balance BOTH readers exactly when final=start+net.
    # Maximum-entropy weights retain all eligible edges with equal total mass per scene.
    matrices = []
    for scene in scenes:
        edges = [e for e in scene["edges"] if {"route_opposed", "start_opposed"}.intersection(e["conflicts"])]
        scene["balanced"] = edges
        matrices.append(np.array([e["votes"] for e in edges]) - 0.5)

    def objective(beta):
        logits = [m @ beta for m in matrices]
        loss = np.mean([logsumexp(u) for u in logits])
        grad = np.mean([softmax(u) @ m for u, m in zip(logits, matrices)], axis=0)
        return loss + 1e-7 * (beta @ beta), grad + 2e-7 * beta

    opt = minimize(
        objective, np.zeros(len(READERS)), jac=True, method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-8}
    )
    vals = []
    for scene, matrix in zip(scenes, matrices):
        weights = softmax(matrix @ opt.x)
        scene["balanced"] = [[e["high"], e["low"], float(w)] for e, w in zip(scene["balanced"], weights)]
        vals.append(weights @ (matrix + 0.5))
    return np.asarray(vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("items", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("refusing to overwrite a frozen design")
    quota = 8 if a.pilot else 80
    records = [json.loads(l) for l in (a.items / "items.jsonl").open()]
    if len(records) != 3 * quota or len({r["seed"] for r in records}) != len(records):
        raise ValueError("wrong scene count or repeated seed")
    scenes = []
    for r in records:
        p = a.items / f"source_{r['seed']:09d}.npz"
        with np.load(p) as z:
            frames = z["frames"]
            infos = scores(r, frames, z["box_tokens"], z["hopper_px"], z["hopper_ring"])
            behavioral = behavior_validity(r, infos, frames, z["box_tokens"])
        scenes.append(
            dict(
                seed=r["seed"],
                shape=r["meta"][NAMES[0]]["shape"],
                sha256=digest(p),
                info=infos,
                behavior=behavioral,
                edges=candidates(infos),
            )
        )
    shapes = [s["shape"] for s in scenes]
    if sorted(shapes.count(k) for k in set(shapes)) != [quota] * 3:
        raise ValueError("incorrect per-shape quota")
    values = balanced_edges(scenes)
    ci = intervals(values, shapes)
    print(dict(zip(READERS, ci.round(3).tolist())), flush=True)
    coverage = {k: sum(any(k in e["conflicts"] for e in s["edges"]) for s in scenes) for k in CONFLICTS}
    print("eligible scenes", coverage, flush=True)
    qualify = bool(
        np.all(np.maximum(ci[:, 2], 1 - ci[:, 1]) < 0.60)
        and min(coverage.values()) >= (12 if a.pilot else 150)
    )
    effective = [1 / sum(w**2 for _, _, w in s["balanced"]) for s in scenes]
    concentration = dict(
        min=float(min(effective)), median=float(np.median(effective)), max=float(max(effective))
    )
    for s in scenes:
        for e in s["edges"]:
            del e["votes"]
    save(
        a.out,
        dict(
            items=str(a.items.resolve()),
            records_sha256=digest(a.items / "items.jsonl"),
            n=len(scenes),
            pilot=a.pilot,
            qualified=qualify,
            coverage=coverage,
            effective_pairs=concentration,
            controls=dict(zip(READERS, ci.tolist())),
            scenes=scenes,
        ),
    )
    print("qualified", qualify)


if __name__ == "__main__":
    main()
