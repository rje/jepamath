"""Frozen two-trip endpoints for the 90M panel and a local raw replay."""

import numpy as np
from jepatrain.placement_eval import intervals
from two_trip_choices import choices
from two_trip_confirmation.scoring import WINDOWS

CLASSES = ("first_loaded", "first_empty", "second_loaded", "second_empty")


def verify_rows(rows):
    if len(rows) != 256 or len(set(r["seed"] for r in rows)) != 256:
        raise ValueError("Expected 256 held-out layouts")
    for i, r in enumerate(rows):
        c = i // 64
        s = r["seed"]
        if not 90000000 + c * 10000 <= s < 90000000 + c * 10000 + 640:
            raise ValueError("Incorrect 90M namespace or cell order")
        if "cell" in r and r["cell"] != c:
            raise ValueError("Wrong cell")
        if (
            r.get("starting_count", r.get("start", 1 + c // 2)) != 1 + c // 2
            or r.get("side", r.get("hopper", ("left", "right")[c % 2]))
            != ("left", "right")[c % 2]
        ):
            raise ValueError("Incorrect physical cell")
    return [r["seed"] for r in rows]


def summarize(rows, ids):
    if [r["seed"] for r in rows] != ids or len(ids) != 256 or len(set(ids)) != 256:
        raise ValueError("Different raw-score rows")
    raw = {k: choices([row["scores"][k] for row in rows]) for k in WINDOWS}
    for view, missing in [
        ("pre", ("first", "second")),
        ("still", ("first", "second")),
        ("second_only", ("first",)),
        ("first_only", ("second",)),
    ]:
        if any(not np.all(raw[view][bit + "_balanced"] == 0.5) for bit in missing):
            raise ValueError(f"Unexpected information about a missing load in {view}")
    metrics = {k: {m: intervals(v) for m, v in s.items()} for k, s in raw.items()}
    delta = {}
    for bit, removed in [("first", "second_only"), ("second", "first_only")]:
        delta[bit] = intervals(
            raw["late"][bit + "_balanced"] - raw[removed][bit + "_balanced"]
        )
    gates = {
        k: {bit: metrics[k][bit][1] > cut for bit in CLASSES}
        for k, cut in [("visible", 0.75), ("late", 0.60)]
    }
    gates["history"] = {k: x[1] >= 0.10 for k, x in delta.items()}
    gates["count"] = {"four_way": metrics["late"]["four_way_final_count"][1] > 0.50}
    # Ordered cells are 1/left, 1/right, 2/left, 2/right; keep every history within a layout.
    groups = {
        str(count): {
            k: {n: intervals(x[index]) for n, x in vals.items()}
            for k, vals in raw.items()
        }
        for count, index in [(1, slice(0, 128)), (2, slice(128, 256))]
    }
    return dict(
        windows=metrics,
        full_minus_trip_removed=delta,
        starting_inventory=groups,
        criteria=gates,
        passed=all(all(s.values()) for s in gates.values()),
    )
