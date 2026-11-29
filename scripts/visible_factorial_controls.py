"""Measure camera legibility and scalar shortcuts across independently varied size and field settings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from scipy.spatial.distance import pdist

from jepatrain.placement_eval import intervals
from site_choice_score import wins
from visible_shape_control import second_elongation


def describe(frame, empty, keep, display):
    mask = (np.abs(frame.astype(np.int16) - empty).max(-1) > 10) & keep
    cc, n = label(mask, np.ones((3, 3), bool))
    area = np.bincount(cc.ravel(), minlength=n + 1)[1:]
    area = np.sort(area[area >= 3])
    radii = np.asarray(display["radii_m"])
    physical = np.sort(radii**2)
    y, x = np.nonzero(mask)
    edges = sum(np.count_nonzero(np.diff(np.pad(mask, 1), axis=i)) for i in (0, 1))
    return dict(
        rgb_components=len(area),
        rgb_area=int(mask.sum()),
        rgb_perimeter=int(edges),
        rgb_span=float(np.ptp(y) + np.ptp(x)) if len(x) else 0.0,
        rgb_second_aspect=second_elongation(mask),
        rgb_second_over_largest=float(area[-2] / area[-1]) if len(area) >= 2 else 0.0,
        rgb_area_over_largest=float(mask.sum() / max(area, default=1)),
        physical_area=float(np.pi * physical.sum()),
        physical_perimeter=float(2 * np.pi * radii.sum()),
        physical_maximum=float(physical[-1]),
        physical_second_over_largest=float(physical[-2] / physical[-1]),
        physical_area_over_largest=float(physical.sum() / physical[-1]),
        center_span=float(pdist(display["xy_m"]).max()),
    )


def trial(values):
    """Three counts, four nuisance settings, one query and four independent exemplars each."""
    results = []
    for lower in (0, 1):
        truths = []
        signed = []
        for count in (lower, lower + 1):
            q = values[count, :, 0]
            gaps = np.abs(
                q[None, :, None, None] - values[lower : lower + 2, None, :, 1:]
            ).mean(-1)
            # Shape: competing count, query setting, bank setting. Query and bank nuisance settings cross fully.
            diff = gaps[1] - gaps[0] if count == lower else gaps[0] - gaps[1]
            signed.append(diff)
            truths.append(wins(diff))
        results.append((truths, signed))
    return np.array([v[0] for v in results]), np.array([v[1] for v in results])


def layout_controls(root, r):
    records = []
    p = root / r["file"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
        raise ValueError("Changed pilot")
    with np.load(p) as z:
        frames = z["images"].reshape(60, 4, 128, 128, 3)[:, -1]
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        descriptions = []
        empty = z["empty"][-1]
        for idx, d in enumerate(r["displays"]):
            n, s, f, rep = np.unravel_index(idx, (3, 2, 2, 5))
            if (d["count"], d["size"], d["field"], d["replicate"]) != (
                n + 2,
                s,
                f,
                rep,
            ):
                raise ValueError("Different bank ordering")
            desc = describe(frames[idx], empty, keep, d)
            descriptions.append(desc)
            records.append(
                dict(
                    seed=r["seed"],
                    count=d["count"],
                    size=s.item(),
                    field=f.item(),
                    rep=rep.item(),
                    **desc,
                )
            )
        vals = {
            k: np.asarray([a[k] for a in descriptions]).reshape(3, 4, 5)
            for k in descriptions[0]
        }
    return records, {k: trial(v)[0] for k, v in vals.items()}


def analyze(root, layouts=16, workers=1):
    rows = [
        r
        for c in range(4)
        for r in json.loads((root / f"cell-{c}/manifest.json").read_text())["rows"]
    ]
    if len(rows) != layouts or len({r["seed"] for r in rows}) != layouts:
        raise ValueError("Incomplete layout inventory")
    worker = partial(layout_controls, root)
    if workers == 1:
        detail = list(map(worker, rows))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            detail = list(pool.map(worker, rows, chunksize=2))
    records = [r for part, _ in detail for r in part]
    allmetrics = [scores for _, scores in detail]
    mincore = min(d["min_core_pixels"] for r in rows for d in r["displays"])
    stats = {}
    rare = {}
    for k in allmetrics[0]:
        scores = np.stack([r[k] for r in allmetrics])
        stats[k] = {str(2 + i): intervals(scores[:, i].mean((1, 2, 3))) for i in (0, 1)}
        rare[k] = {
            str(2 + i): [int((scores[:, i, v] == 0).sum()) for v in (0, 1)]
            for i in (0, 1)
        }
    return dict(
        layouts=layouts,
        displays=len(records),
        correct_visible_inventories=sum(
            r["count"] == r["rgb_components"] for r in records
        ),
        per_count={
            str(n): [
                sum(r["count"] == r["rgb_components"] == n for r in records),
                sum(r["count"] == n for r in records),
            ]
            for n in (2, 3, 4)
        },
        min_core_pixels=mincore,
        balanced_bank_accuracy=stats,
        disagreements_by_count_on_lower_upper=rare,
        records=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--layouts", type=int, default=16)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(json.dumps(analyze(a.root, a.layouts, a.workers), indent=2, allow_nan=False))
