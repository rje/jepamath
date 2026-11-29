"""Score absolute candidate choices for matched loaded and empty claw paths."""

import numpy as np

from jepatrain.placement_eval import intervals
from site_choice_score import wins


def measures(distances):
    # Dimensions: layout, loaded/empty grasp, path A/B, unchanged/occupied A/occupied B bank.
    d = np.asarray(distances)
    if d.ndim != 4 or d.shape[1:] != (2, 2, 3) or not np.isfinite(d).all():
        raise ValueError("Expected finite candidate distances for every grasp and path")
    site = np.stack([d[:, :, 0, 1], d[:, :, 1, 2]], axis=-1)
    margin = d[:, :, :, 0] - site
    add, unchanged = wins(margin[:, 0]), wins(-margin[:, 1])
    return dict(
        loaded_addition=add.mean(axis=1),
        empty_unchanged=unchanged.mean(axis=1),
        balanced=((add + unchanged) / 2).mean(axis=1),
        both_correct=(add * unchanged).mean(axis=1),
        loaded_ranks_higher=wins(margin[:, 0] - margin[:, 1]).mean(axis=1),
    )


def summarize(windows):
    required = {"visible", "pre", "early", "late", "still_late"}
    if not required.issubset(windows):
        raise ValueError("Missing prespecified movie or control")
    stats = {key: measures(raw) for key, raw in windows.items()}
    if any(len(st["balanced"]) != 256 for st in stats.values()):
        raise ValueError("Expected all 256 complete layouts")
    for key in ("pre", "still_late"):
        if not np.all(stats[key]["balanced"] == 0.5) or not np.all(
            stats[key]["loaded_ranks_higher"] == 0.5
        ):
            raise ValueError(
                "Matched controls should give the same forecast on either grasp"
            )
    out = {
        key: {name: intervals(v) for name, v in st.items()} for key, st in stats.items()
    }
    benefit = intervals(stats["late"]["balanced"] - stats["still_late"]["balanced"])
    gates = {
        name: min(out[window][k][1] for k in ("loaded_addition", "empty_unchanged"))
        > cutoff
        for name, window, cutoff in (
            ("revealed", "visible", 0.75),
            ("late", "late", 0.60),
        )
    }
    gates["history"] = benefit[1] >= 0.10
    return dict(
        windows=out,
        late_movie_minus_still_balanced=benefit,
        criteria=gates,
        passed=all(gates.values()),
    )
