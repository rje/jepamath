"""Audit two-load versus one-load comparisons where the transported amounts agree or conflict."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from jepatrain.placement_eval import intervals
from site_choice_score import wins


def summarize(root, calibration, family=88):
    threshold = json.loads(calibration.read_text())["threshold_pixels"]
    rows, failures = [], Counter()
    for cell in range(4):
        folder = root / f"cell-{cell}"
        m = json.loads((folder / "manifest.json").read_text())
        if len(m["rows"]) != 4:
            raise ValueError("Expected four development layouts per cell")
        failures.update(m["exclusions"])
        for row in m["rows"]:
            f = folder / f"{row['seed']}.npz"
            if (
                row["cell"] != cell
                or row["seed"] // 1_000_000 != family
                or hashlib.sha256(f.read_bytes()).hexdigest() != row["sha256"]
            ):
                raise ValueError("Material panel provenance")
            rows.append(row)
    dims = np.asarray([r["half_extents_xy_m"] for r in rows])
    footprints = 4 * dims.prod(-1)
    diagonals = 2 * np.linalg.norm(dims, axis=-1)
    if (
        not np.allclose(
            footprints / footprints[:, :1],
            [1.0, 2.0, 2.56 if family == 88 else 0.96 / 0.22],
            rtol=1e-12,
            atol=0,
        )
        or np.ptp(diagonals, axis=1).max() > 1e-12
    ):
        raise ValueError("Physical amount manipulation or diagonal mismatch")
    areas = np.asarray([r["foreground_areas"] for r in rows])
    if (
        areas.shape != (16, 3, 4, 2)
        or threshold != 195
        or not np.array_equal(
            areas[:, :, 0, :],
            np.broadcast_to(areas[:, :1, 0, :], areas[:, :, 0, :].shape),
        )
    ):
        raise ValueError("Fixed rule or common empty observation")
    # Treat ties at the transferred threshold as a fair coin on either trip.
    hit = wins(areas - threshold)
    truth = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    occ = np.zeros(areas.shape[:3] + (3,))
    for pattern in truth:
        mass = np.where(pattern, hit, 1 - hit).prod(-1)
        occ[:, :, :, pattern.sum()] += mass
    exact = np.take_along_axis(
        occ,
        np.broadcast_to(truth.sum(1)[None, None, :, None], occ.shape[:3] + (1,)),
        axis=-1,
    )[..., 0]
    # Subtract each trip's empty claw, then accumulate the excess changed pixels.
    excess = (areas - areas[:, :, 0:1, :]).sum(-1)
    comparisons = {}
    for s, name in enumerate(
        ("count_and_amount_agree", "equal_added_amount", "count_and_amount_oppose")
    ):
        prefer_area = wins(excess[:, 0, 3, None] - excess[:, s, 1:3])
        high = occ[:, 0, 3, :]
        low = occ[:, s, 1:3, :]
        order = np.zeros((len(rows), 2))
        for h in range(3):
            for l in range(3):
                order += high[:, h, None] * low[:, :, l] * ((h > l) + 0.5 * (h == l))
        comparisons[name] = dict(
            two_small_area_divided_by_single=float(
                (2 * footprints[:, 0] / footprints[:, s]).mean()
            ),
            summed_foreground_area_ranks_two_above_one=intervals(prefer_area.mean(1)),
            thresholded_event_count_ranks_two_above_one=intervals(order.mean(1)),
        )
    return dict(
        layouts=len(rows),
        histories=len(rows) * 12,
        exclusions=dict(failures),
        threshold_pixels=threshold,
        fixed_diagonal_max_difference_m=float(np.ptp(diagonals, axis=1).max()),
        min_payload_pixels=min(r["min_carry_pixels"] for r in rows),
        min_revealed_pixels=min(r["min_reveal_pixels"] for r in rows),
        max_path_difference_m=max(r["max_matched_path_distance_m"] for r in rows),
        exact_count_given_start_by_size={
            k: intervals(exact[:, j].mean(1))
            for j, k in enumerate(("small", "medium", "large"))
        },
        comparisons=comparisons,
        notes="One physical height throughout. Footprint, volume and mass share the ratios. The discrete rule uses the known starting inventory for exact counts and a fixed time on each trip. All figures are development stimulus diagnostics.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("--family", type=int, choices=(88, 89), default=88)
    a = p.parse_args()
    print(
        json.dumps(
            summarize(a.root, a.calibration, a.family), indent=2, allow_nan=False
        )
    )
