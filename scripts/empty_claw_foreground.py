"""Test whether remembering foreground area can identify a loaded grasp on a fixed path."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from jepatrain.placement_eval import intervals
from screened_bias_check import best_threshold, metrics
from site_choice_score import wins


def foreground_area(queries, hopper, frame, reference_frame=7):
    reference = queries[:, :, reference_frame].astype(np.int16)
    current = queries[:, :, frame].astype(np.int16)
    changed = np.abs(current - reference).max(axis=-1) > 10
    return (changed & ~hopper.astype(bool)).sum(axis=(-2, -1))


def read_panel(root, family, per_cell):
    rows = json.loads((root / "manifest.json").read_text())["rows"]
    ids = [r["seed"] for r in rows]
    if len(set(ids)) != 4 * per_cell or len(ids) != len(set(ids)):
        raise ValueError("Unexpected layout inventory")
    if {i // 1_000_000 for i in ids} != {family} or np.bincount(
        [r["cell"] for r in rows], minlength=4
    ).tolist() != [per_cell] * 4:
        raise ValueError("Incorrect family or cell counts")
    early, late = [], []
    for row in rows:
        p = root / row.get("file", f"{row['seed']}.npz")
        if hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unrecognized movie at {p}")
        with np.load(p) as z:
            q, hopper = z["queries"], z["hopper"]
            early.append(foreground_area(q, hopper, 16))
            tail = foreground_area(q, hopper, 26)
            if not np.array_equal(tail[0], tail[1]):
                raise ValueError("Late footprint differs on a matched path")
            late.append(tail)
    return np.asarray(early), np.asarray(late)


def run(development, test):
    fit, _ = read_panel(development, 76, 4)
    threshold = best_threshold(fit)
    early, late = read_panel(test, 79, 64)
    report = {}
    for name, values in (("observed_at_4s", early), ("observed_at_6_5s", late)):
        m = metrics(values, threshold)
        report[name] = {
            "loaded": intervals(m["incoming"]),
            "empty": intervals(m["returned"]),
            "balanced": intervals(m["balanced"]),
            "loaded_ranks_higher": intervals(wins(values[:, 0] - values[:, 1]).mean(1)),
        }
    return dict(
        method="Count RGB pixels outside the hopper that changed by more than 10 in any channel since 1.75 s. Larger area predicts a load.",
        fit_layouts=len(fit),
        test_layouts=len(early),
        threshold_pixels=threshold,
        fit_balanced=float(metrics(fit, threshold)["balanced"].mean()),
        **report,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("development", type=Path)
    p.add_argument("test", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.development, args.test), indent=2, allow_nan=False))
