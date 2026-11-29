"""Check transfer of the previously fitted foreground-area rule to two fixed claw trips."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from empty_claw_foreground import foreground_area
from jepatrain.placement_eval import intervals


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, calibration):
    manifest = json.loads((root / "manifest.json").read_text())
    fit = json.loads(calibration.read_text())
    if fit["fit_layouts"] != 16 or fit["threshold_pixels"] != 195:
        raise ValueError("Unexpected single-transfer calibration")
    truth = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    areas = []
    for row in manifest["rows"]:
        path = root / f"{row['seed']}.npz"
        if (
            digest(path) != row["sha256"]
            or row["final_counts"] != (truth.sum(1) + row["starting_count"]).tolist()
        ):
            raise ValueError(f"Unexpected layout or final inventory in {path.name}")
        with np.load(path) as z:
            q = z["queries"].reshape(2, 2, 56, 128, 128, 3)
            areas.append(
                [
                    foreground_area(q, z["hopper"], at, reference).reshape(4)
                    for reference, at in ((7, 16), (29, 38))
                ]
            )
    areas = np.asarray(areas).transpose(0, 2, 1)
    threshold = fit["threshold_pixels"]
    # The earlier single-trip rule split ties. Marginalize a fair flip per tied trip.
    probability = (areas > threshold).astype(float) + 0.5 * (areas == threshold)
    right = np.where(truth, probability, 1 - probability)
    count_prob = np.zeros(areas.shape[:2])
    for pattern in truth:
        p = np.where(pattern, probability, 1 - probability).prod(axis=-1)
        count_prob += p * (pattern.sum() == truth.sum(axis=1))
    n = len(manifest["rows"])
    return dict(
        study="Two fixed paths with four loading patterns. Development pilot without model scoring.",
        layouts=n,
        histories=n * 4,
        threshold_pixels=threshold,
        calibration_sha256=digest(calibration),
        manifest_sha256=digest(root / "manifest.json"),
        exclusions=manifest["rejected"],
        exact_final_count_given_start=intervals(count_prob.mean(1)),
        correct_both_loads=intervals(right.prod(-1).mean(1)),
        per_trip_accuracy=intervals(right.mean(1)),
        per_pattern_exact_count=intervals(count_prob),
        order=["empty/empty", "empty/loaded", "loaded/empty", "loaded/loaded"],
        best_exact_count_using_only_one_trip_given_start=0.5,
        min_carry_pixels=min(r["min_payload_pixels"] for r in manifest["rows"]),
        min_revealed_object_pixels=min(
            r["min_revealed_pixels"] for r in manifest["rows"]
        ),
        max_loaded_claw_difference_m=max(
            r["max_claw_path_error_m"] for r in manifest["rows"]
        ),
        max_final_stock_difference_m=max(
            r["max_final_stock_difference_m"] for r in manifest["rows"]
        ),
        notes="The baseline is given its initial count, uses two fixed times and may exploit size. Intervals resample layouts conditional on the calibration and this development generator.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("calibration", type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.root, a.calibration), allow_nan=False, indent=2))
