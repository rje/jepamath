"""Score whether a loaded or empty incoming/outgoing trip predicts the actual box ending."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from site_choice_score import wins


def choices(distances):
    d = np.asarray(distances)
    if d.ndim != 3 or d.shape[1:] != (4, 3) or not np.isfinite(d).all():
        raise ValueError(
            "Expected four histories and three finite ending-bank distances"
        )
    # Bank order is removal, unchanged, addition. Query order is loaded/empty on each path.
    result = {}
    for name, first, changed in (("incoming", 0, 2), ("outgoing", 2, 0)):
        result[name + "_loaded"] = wins(d[:, first, 1] - d[:, first, changed])
        result[name + "_empty"] = wins(d[:, first + 1, changed] - d[:, first + 1, 1])
        result[name + "_balanced"] = (
            result[name + "_loaded"] + result[name + "_empty"]
        ) / 2
    nearest = np.abs(d - d.min(-1, keepdims=True)) <= 1e-12
    credit = nearest / nearest.sum(-1, keepdims=True)
    result["three_way_final_count"] = credit[:, np.arange(4), [2, 1, 0, 1]].mean(1)
    return result


def pilot(root):
    from empty_claw_foreground import foreground_area
    from screened_motion_memory import direction

    rows = []
    collected = {key: [] for key in ("reveal", "covered")}
    for cell in range(4):
        manifest = json.loads((root / f"cell-{cell}/manifest.json").read_text())
        for row in manifest["rows"]:
            path = root / row["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Pilot input changed")
            with np.load(path) as z:
                q, hopper, box = z["queries"], z["hopper"], z["box"]
                area = foreground_area(q.reshape(2, 2, *q.shape[1:]), hopper, 16)
                keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
                bank = z["alternatives"][:, :, keep, :].astype(np.int16)
                for name, idx in (("reveal", [-4, -3, -2, -1]), ("covered", [26] * 4)):
                    obs = q[:, idx][:, :, keep, :].astype(np.int16)
                    dist = np.abs(obs[:, None] - bank[None]).mean((2, 3, 4))
                    collected[name].append(dist.reshape(4, 3, 4).mean(-1))
                motion = [direction(clip, hopper, box) for clip in q]
                rows.append(
                    dict(
                        **row,
                        changed_pixels_at_4s=area.tolist(),
                        direction_at_4s=motion,
                    )
                )

    if len(rows) != 16 or len({r["seed"] for r in rows}) != 16:
        raise ValueError("Development panel must contain sixteen unique layouts")
    area = np.array([r["changed_pixels_at_4s"] for r in rows])
    motion = np.array([r["direction_at_4s"] for r in rows]).reshape(-1, 2, 2)
    signed = np.array([1, -1])[
        None, :, None
    ]  # Direction of either path, loaded or empty
    direction_hit = wins(signed * motion)
    area_hit = wins((area - 195) * np.array([1, -1])[None, None, :])
    # An empty claw predicts zero regardless of direction. A loaded one must also have the right sign.
    change = np.sign(motion) * (area > 195)
    change_truth = np.array([[1, 0], [-1, 0]])
    exact = (change == change_truth).astype(float)
    # Average over the two foreground decisions when area ties the frozen threshold.
    exact = np.where(
        area == 195,
        0.5 * ((np.sign(motion) == change_truth).astype(float) + (change_truth == 0)),
        exact,
    )
    pixel = {k: choices(v) for k, v in collected.items()}
    for k in ("incoming_balanced", "outgoing_balanced"):
        if not np.all(pixel["covered"][k] == 0.5):
            raise ValueError(
                "Matched covered images do not give chance balanced choices"
            )

    def aggregate(use):
        return dict(
            ending_bank_rgb={
                k: {key: float(x[use].mean()) for key, x in scores.items()}
                for k, scores in pixel.items()
            },
            payload_foreground=area_hit[use].mean(0).tolist(),
            claw_direction=direction_hit[use].mean(0).tolist(),
            signed_change_from_motion=exact[use].mean(0).tolist(),
        )

    return dict(
        layouts=len(rows),
        roles=[
            "incoming loaded",
            "incoming empty",
            "outgoing loaded",
            "outgoing empty",
        ],
        motion_matrix="Rows are incoming/outgoing paths. Columns are loaded/empty.",
        frozen_area_threshold_pixels=195,
        provided_start_for_exact_count=True,
        results={
            name: aggregate(
                np.array([n == 0 or r["starting_count"] == n for r in rows])
            )
            for name, n in (("all", 0), ("start_one", 1), ("start_two", 2))
        },
        min_loaded_pixels_at_4s=np.min(
            [r["loaded_pixels_at_4s"] for r in rows], axis=0
        ).tolist(),
        max_undisturbed_stock_shift_m=max(
            r["max_undisturbed_stock_shift_m"] for r in rows
        ),
        model_results=None,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    print(json.dumps(pilot(p.parse_args().pilot), indent=2, allow_nan=False))
