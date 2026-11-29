"""Measure whether each of two loads changes the preferred ending on a fixed route."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from jepatrain.placement_eval import intervals
from site_choice_score import wins


def choices(distances):
    d = np.asarray(distances)
    if d.ndim != 3 or d.shape[1:] != (4, 4) or not np.isfinite(d).all():
        raise ValueError(
            "Expected four histories and four finite ending-bank distances"
        )
    histories = np.arange(4)
    correct = d[:, histories, histories]
    out = {}
    for bit, name in ((2, "first"), (1, "second")):
        # Hold the other load fixed in the two candidate endings.
        hit = wins(d[:, histories, histories ^ bit] - correct)
        loaded = (histories & bit) != 0
        out[name + "_loaded"] = hit[:, loaded].mean(1)
        out[name + "_empty"] = hit[:, ~loaded].mean(1)
        out[name + "_balanced"] = hit.mean(1)
    nearest = np.abs(d - d.min(-1, keepdims=True)) <= 1e-12
    credit = nearest / nearest.sum(-1, keepdims=True)
    counts = np.array([0, 1, 1, 2])
    out["four_way_pattern"] = credit[:, histories, histories].mean(1)
    out["four_way_final_count"] = (credit * (counts[:, None] == counts)).sum(-1).mean(1)
    return out


def pixel_control(root, banks):
    rows = json.loads((banks / "manifest.json").read_text())["rows"]
    collected = {k: [] for k in ("reveal", "covered")}
    for row in rows:
        qpath = root / f"{row['seed']}.npz"
        bpath = banks / qpath.name
        for path, key in ((qpath, "query_sha256"), (bpath, "bank_sha256")):
            if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                raise ValueError("Changed two-trip input")
        with np.load(qpath) as q, np.load(bpath) as b:
            keep = b["box"].repeat(8, 0).repeat(8, 1) & ~q["hopper"]
            candidates = b["alternatives"][:, :, keep, :].astype(np.int16)
            for key, frames in (
                ("reveal", q["queries"][:, -4:]),
                ("covered", q["queries"][:, [50] * 4]),
            ):
                query = frames[:, :, keep, :].astype(np.int16)
                pixel_dist = np.abs(query[:, None] - candidates[None]).mean((2, 3, 4))
                collected[key].append(pixel_dist.reshape(4, 4, 4).mean(-1))
    return {
        k: {name: intervals(v) for name, v in choices(ds).items()}
        for k, ds in collected.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("queries", type=Path)
    p.add_argument("banks", type=Path)
    a = p.parse_args()
    print(json.dumps(pixel_control(a.queries, a.banks), indent=2, allow_nan=False))
