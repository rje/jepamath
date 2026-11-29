"""Check a fixed, pixel-only trajectory cue on the already scored first screen panel."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from jepatrain.placement_eval import intervals
from site_choice_score import wins


def direction(route, hopper, box, indices=(7, 14, 16)):
    """Project the change in moving-foreground position on the hopper-to-box image axis."""
    box_center = np.argwhere(np.repeat(np.repeat(box, 8, axis=0), 8, axis=1)).mean(0)
    axis = box_center - np.argwhere(hopper).mean(0)
    axis /= np.linalg.norm(axis)
    reference = route[indices[0]].astype(np.int16)
    locations = []
    for index in indices[1:]:
        foreground = (
            np.abs(route[index].astype(np.int16) - reference).max(-1) > 10
        ) & ~hopper
        if not foreground.any():
            return 0.0
        locations.append(np.argwhere(foreground).mean(0))
    return float((locations[1] - locations[0]) @ axis)


def fit_threshold(fit_root, held_ids):
    samples = []
    ids = set()
    for cell in range(4):
        manifest = json.loads((fit_root / f"fit-{cell}" / "manifest.json").read_text())
        for row in manifest["rows"]:
            if row["shadows"]:
                continue
            ids.add(row["seed"])
            source = fit_root / row["file"]
            if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Open fit scene hash mismatch")
            with np.load(source) as z:
                samples.append(
                    [
                        direction(q, z["hopper"].astype(bool), z["box"].astype(bool))
                        for q in z["queries"]
                    ]
                )
    if len(ids) != 256 or len(samples) != 256 or ids & held_ids:
        raise ValueError("Open fit inventory changed or overlaps evaluation")
    values = np.asarray(samples)
    unique = np.unique(values)
    boundaries = np.r_[
        np.nextafter(unique[0], -np.inf),
        (unique[:-1] + unique[1:]) / 2,
        np.nextafter(unique[-1], np.inf),
    ]
    # Count each label equally, independent of the two destinations in every layout.
    accuracy = (
        np.mean(values[:, 0, None] < boundaries, axis=0)
        + np.mean(values[:, 1:, None] > boundaries, axis=(0, 1))
    ) / 2
    best = np.flatnonzero(accuracy == accuracy.max())
    return float(boundaries[best[len(best) // 2]]), float(accuracy.max())


def run(root):
    mp = root / "reserved/manifest.json"
    rows = json.loads(mp.read_text())["rows"]
    if len(rows) != 256 or len({r["seed"] for r in rows}) != 256:
        raise ValueError("Wrong panel inventory")
    threshold, fit_accuracy = fit_threshold(
        root.parent / "paired-future-s0/scenes", {r["seed"] for r in rows}
    )
    outputs = {k: [] for k in ("open", "hidden")}
    for row in rows:
        source = root / "scenes" / row["file"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Scene no longer matches the scored panel")
        with np.load(source) as z:
            for view in outputs:
                hopper = z[view + "_hopper"].astype(bool)
                box = z[view + "_box"].astype(bool)
                queries = z[view + "_queries"]
                scores = [direction(q, hopper, box) for q in queries]
                outputs[view].append(scores)
    report = {}
    for view, rowscores in outputs.items():
        scores = np.asarray(rowscores)
        incoming = wins(scores[:, 1:]).mean(1)
        returned = wins(-scores[:, 0])
        report[view] = {
            k: intervals(v)
            for k, v in dict(
                incoming=incoming,
                correct_return=returned,
                balanced=(incoming + returned) / 2,
                relative_order=wins(scores[:, 1:] - scores[:, :1]).mean(1),
                tied_incoming=np.isclose(scores[:, 1:], 0, atol=1e-12).mean(1),
                tied_return=np.isclose(scores[:, 0], 0, atol=1e-12).astype(float),
            ).items()
        }
        fit_incoming = wins(scores[:, 1:] - threshold).mean(1)
        fit_return = wins(threshold - scores[:, 0])
        report[view]["open_fit_threshold"] = dict(
            incoming=intervals(fit_incoming),
            correct_return=intervals(fit_return),
            balanced=intervals((fit_incoming + fit_return) / 2),
        )
    return dict(
        fit_open_shadowfree_layouts=256,
        threshold_pixels=threshold,
        fit_balanced=fit_accuracy,
        layouts=len(rows),
        panel_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),
        method="Store projected foreground displacement from 3.50 to 4.00 s relative to reference at 1.75 s. Positive denotes an addition, negative a return, zero is a half-credit tie.",
        summary=report,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(run(p.parse_args().root), indent=1, allow_nan=False))
