"""Preregistered class, history, three-way and nonempty subtraction endpoints."""

import numpy as np

from jepatrain.placement_eval import intervals
from signed_payload_choices import choices


WINDOWS = ("visible", "pre", "late", "still")
CLASSES = ("incoming_loaded", "incoming_empty", "outgoing_loaded", "outgoing_empty")


def views(q):
    if q.shape != (4, 32, 128, 128, 3) or q.dtype != np.uint8:
        raise ValueError("Expected 4 signed physical histories and 32 frames")
    yield "pre", q[:, np.arange(20) % 4]
    yield "late", q[:, 7:27]
    yield "still", np.repeat(q[:, 26:27], 20, axis=1)


def verify_rows(rows):
    if len(rows) != 256 or len({r["seed"] for r in rows}) != 256:
        raise ValueError("Incorrect 96M layout inventory")
    for i, r in enumerate(rows):
        cell = i // 64
        seed = r["seed"]
        start = 1 + cell // 2
        base = 96_000_000 + 10_000 * cell
        if (
            not base <= seed < base + 1280
            or r["cell"] != cell
            or r["starting_count"] != start
            or r["file"] != f"cell-{cell}/{seed}.npz"
            or len(r["sha256"]) != 64
            or r["final_counts"] != [start + 1, start, start - 1, start]
        ):
            raise ValueError("Unexpected signed layout or class order")
    return [r["seed"] for r in rows]


def summarize(rows, ids):
    if [r["seed"] for r in rows] != ids or len(ids) != 256:
        raise ValueError("Incomplete signed raw scores")
    scores = {k: choices([r["scores"][k] for r in rows]) for k in WINDOWS}
    signs = ("incoming_balanced", "outgoing_balanced")
    if any(
        not np.all(scores[k][sign] == 0.5) for k in ("pre", "still") for sign in signs
    ):
        raise ValueError("Shared observed histories have unequal balanced choices")
    by_start = {
        name: {
            view: {key: intervals(val[indices]) for key, val in values.items()}
            for view, values in scores.items()
        }
        for name, indices in (
            ("all", slice(None)),
            ("start_one", slice(0, 128)),
            ("start_two", slice(128, 256)),
        )
    }
    delta = {k: intervals(scores["late"][k] - scores["still"][k]) for k in signs}
    criteria = {
        "reveal": all(by_start["all"]["visible"][k][1] > 0.75 for k in CLASSES),
        "late": all(by_start["all"]["late"][k][1] > 0.60 for k in CLASSES),
        "nonempty_removal": all(
            by_start["start_two"]["late"][k][1] > 0.60
            for k in ("outgoing_loaded", "outgoing_empty")
        ),
        "history": all(v[1] >= 0.10 for v in delta.values()),
        "unrestricted_count": by_start["all"]["late"]["three_way_final_count"][1]
        > 0.50,
    }
    return dict(
        by_start=by_start,
        movie_minus_repeated=delta,
        criteria=criteria,
        passed=all(criteria.values()),
    )
