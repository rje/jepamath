"""Apply the frozen two-trip criteria to the forecast with supplied event boundaries."""
import numpy as np
from jepatrain.placement_eval import intervals
from two_trip_choices import choices
from two_trip_confirmation.rules import summarize


def report(rows, ids):
    old = summarize(rows, ids)
    renamed = {"late":"sum", "first_only":"first_event", "second_only":"second_event"}
    aliased = [dict(seed=r["seed"], scores={**r["scores"], **{a:r["scores"][b] for a,b in renamed.items()}}) for r in rows]
    full = summarize(aliased, ids)
    raw = {k:choices([r["scores"][k] for r in rows]) for k in ("midpoint","sum","late")}
    gain = intervals(raw["sum"]["four_way_final_count"] - raw["late"]["four_way_final_count"])
    return dict(compressed=old, composed=full, midpoint={k:intervals(v) for k,v in raw["midpoint"].items()},
                same_anchor={k:sum(r["same_anchor"][k] for r in rows) for k in ("first_event","second_event")},
                composed_minus_compressed_final_count=gain,
                passed=bool(full["passed"] and gain[1] > 0))
