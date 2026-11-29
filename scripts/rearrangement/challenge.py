"""Freeze nuisance-disagreement contrasts before fitting, then reuse the original 107M scores."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
from jepatrain.placement_eval import intervals
from paired_future_train import atomic_json
from parent_crosscheck import sha
from visible_partition_audit import choices, layout
from rearrangement.qualify import ROOT
from rearrangement.train import bound


def freeze():
    r = ROOT / "arrays"
    m, pin = bound(r / "inputs", "arrays")
    with np.load(r / "inputs/weights.npz") as z:
        w = z["weights"]
        ids = z["seeds"]
    if (
        ids.tolist() != [r["seed"] for r in m["rows"]]
        or sha(r / "inputs/weights.npz") != m["weights"]
    ):
        raise ValueError("Wrong panel weights")
    with ProcessPoolExecutor(8) as pool:
        cue = np.stack(
            [
                v["smallest_over_total_except_largest"]
                for v in pool.map(partial(layout, r), m["rows"], chunksize=4)
            ]
        )
    retained = np.where(cue == 0, w, 0)
    mass = retained.sum((-3, -2, -1))
    eligible = mass >= 1 / 64 - 1e-12
    weights = np.divide(
        retained,
        mass[:, :, None, None, None],
        out=np.zeros_like(w),
        where=eligible[:, :, None, None, None],
    )
    if not np.allclose(weights.sum((-3, -2, -1)), eligible) or np.any(
        (weights > 0) & (cue != 0)
    ):
        raise ValueError("Invalid challenge weights")
    cells = eligible.reshape(4, 64, 2).sum(1)
    sides = cells[::2].sum(0), cells[1::2].sum(0)
    coverage = bool(np.all(cells.sum(0) >= 64) and np.all(np.asarray(sides) >= 16))
    dest = ROOT / "size-challenge"
    dest.mkdir(exist_ok=True)
    f = dest / "contrasts.npz"
    np.savez_compressed(f, seeds=ids, weights=weights, eligible=eligible)
    stats = {}
    for j, n in enumerate((3, 4)):
        good = eligible[:, j]
        eff = 1 / (weights[good, j] ** 2).sum((-3, -2, -1))
        stats[str(n)] = dict(
            eligible=int(good.sum()),
            mean_original_weight=float(mass[:, j].mean()),
            mean_eligible_weight=float(mass[good, j].mean()),
            mean_effective_contrasts=float(eff.mean()),
            size_rule_accuracy=intervals((cue[:, j] * w[:, j]).sum((-3, -2, -1))),
        )
    d = dict(
        arrays=pin,
        weights=sha(f),
        protocol=sha(ROOT / "size-challenge-protocol.md"),
        registered_commit=(ROOT / "size-challenge-commit").read_text().strip(),
        cells=cells.tolist(),
        coverage=coverage,
        classes=stats,
    )
    atomic_json(dest / "qualification.json", d)
    atomic_json(
        Path(__file__).with_name("challenge-identity.json"),
        {"qualification": sha(dest / "qualification.json")},
    )
    print(d, flush=True)


def score():
    dest = ROOT / "size-challenge"
    s = json.loads((dest / "qualification.json").read_text())
    if (
        sha(dest / "qualification.json")
        != json.loads(Path(__file__).with_name("challenge-identity.json").read_text())[
            "qualification"
        ]
    ):
        raise ValueError("Changed challenge qualification")
    _, pin = bound(ROOT / "arrays/inputs", "arrays")
    p = dest / "contrasts.npz"
    if (
        s["arrays"] != pin
        or s["weights"] != sha(p)
        or s["protocol"] != sha(ROOT / "size-challenge-protocol.md")
    ):
        raise ValueError("Challenge weights changed")
    r = ROOT / "results"
    done = json.loads((r / "complete.json").read_text())
    if done["panels"]["arrays"] != pin:
        raise ValueError("Wrong scored panel")
    with np.load(p) as z:
        ids, w, eligible = z["seeds"], z["weights"], z["eligible"]
    reports = {}
    passed = {}
    for parent in ("plain0", "plain1"):
        rows = []
        for start in range(0, 256, 16):
            d = json.loads((r / f"{parent}-arrays-{start:03}.json").read_text())
            if (d["input"], d["model"], d["parent"]) != (pin, done["models"], parent):
                raise ValueError("Wrong model comparison")
            rows.extend(d["rows"])
        if [r["seed"] for r in rows] != ids.tolist():
            raise ValueError("Wrong model row order")
        hits = {
            k: (np.stack([choices(np.array(row[k])) for row in rows]) * w).sum(
                (-3, -2, -1)
            )
            for k in ("true", "shuffled", "native")
        }
        c = {}
        for j, n in enumerate((3, 4)):
            ok = eligible[:, j]
            c[str(n)] = {k: intervals(v[ok, j]) for k, v in hits.items()}
            c[str(n)]["paired_gain"] = intervals(
                (hits["true"] - hits["shuffled"])[ok, j]
            )
        reports[parent] = c
        passed[parent] = s["coverage"] and all(
            v["true"][1] > 0.75 and v["paired_gain"][1] > 0 for v in c.values()
        )
    atomic_json(
        dest / "results.json",
        dict(
            qualification=sha(dest / "qualification.json"),
            model=done["models"],
            parents=reports,
            passed=passed,
            joint=all(passed.values()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "score"))
    if p.parse_args().action == "freeze":
        freeze()
    else:
        score()
