"""Decision rules shared by local raw-score audits and clean-history cloud jobs."""

import numpy as np
from history_confirmation.empty_results import measures, summarize
from postlanding_rules import ARMS, analyze

from jepatrain.placement_eval import intervals

PAYLOAD_WINDOWS = ("visible", "pre", "early", "late", "still_late")


def analyze_history(rows, stage, ids):
    if [r["seed"] for r in rows] != ids or len(set(ids)) != 256:
        raise ValueError("Wrong held-out score inventory")
    if stage in ("open", "opaque"):
        result = analyze(rows, stage, ids)
        # 83M tests independent ordinary/opaque retention; head effects are descriptive.
        result.pop("attribution", None)
        result.pop("attribution_pass", None)
        return result
    if stage != "payload":
        raise ValueError("Incorrect test stage")
    reports = {}
    late = {}
    for head in ARMS:
        raw = {
            window: np.array([row[head][window] for row in rows])
            for window in PAYLOAD_WINDOWS
        }
        if not np.array_equal(
            raw["visible"], [row["intact"]["visible"] for row in rows]
        ):
            raise ValueError("Inconsistent revealed input")
        reports[head] = summarize(raw)
        late[head] = measures(raw["late"])
    gains = {
        other: {
            key: intervals(late["intact"][key] - late[other][key])
            for key in late["intact"]
        }
        for other in ("permuted", "starting")
    }
    return dict(
        by_method=reports,
        intact_absolute=reports["intact"]["passed"],
        paired=gains,
        attribution_pass=all(v["balanced"][1] > 0 for v in gains.values()),
    )
