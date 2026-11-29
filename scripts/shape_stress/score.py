"""Measure whether changing one object's geometry splits its detection or erases it."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from instance_discovery.detect import (
    Detector,
    GroupingHead,
    RADIUS,
    frame_grid,
    predict,
)
from inventory_static.model import load_nets
from motion_grouping.analyze import describe


METRICS = (
    "one_center",
    "miss",
    "split",
    "best_iou",
    "mask_found",
    "exact_count",
    "off_object",
)


def measure(points, masks, focal, partner, count):
    x, y = points.T
    own = focal[y, x]
    on_partner = partner[y, x] if count == 2 else np.zeros_like(own)
    overlap = (masks[own] & focal).sum(axis=(1, 2))
    union = (masks[own] | focal).sum(axis=(1, 2))
    best = np.divide(overlap, union).max(initial=0.0)
    hits = own.sum()
    return [
        hits == 1,
        hits == 0,
        hits > 1,
        best,
        best >= 0.5,
        len(points) == count,
        (~(own | on_partner)).sum(),
    ]


@torch.inference_mode()
def score(folder, refs, models, grouping, detectors, dest, device):
    dest.mkdir(parents=True, exist_ok=True)
    paths = [
        f.parent / (str(row["seed"]) + ".npz")
        for f in sorted(folder.glob("cell-*/manifest.json"))
        for row in json.loads(f.read_text())["rows"]
    ]
    ids = [int(f.stem) for f in paths]
    assert paths and len(ids) == len(set(ids))
    a = torch.arange(-RADIUS, RADIUS + 1, device=device)
    yy, xx = torch.meshgrid(a, a, indexing="ij")
    off = torch.stack([xx.flatten(), yy.flatten()], -1)
    report = {}
    for seed in (0, 1):
        parent = f"plain{seed}"
        encoder, _ = load_nets(refs, models, parent, device)
        ck = torch.load(
            detectors / f"{parent}-detector.pt", map_location="cpu", weights_only=True
        )
        detector = Detector().to(device).eval()
        detector.load_state_dict(ck["detector"])
        group = GroupingHead().to(device).eval()
        group.load_state_dict(
            torch.load(
                grouping / f"{parent}-spatial.pt", map_location="cpu", weights_only=True
            )["head"]
        )
        result = np.zeros((len(paths), 2, 2, 2, len(METRICS)))
        for index, path in enumerate(paths):
            with np.load(path) as z:
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                grid = frame_grid(z["frames"].reshape(-1, 128, 128, 3), z, encoder)
                for g, (partner, size, aspect) in zip(
                    grid, np.ndindex(2, 2, 2), strict=True
                ):
                    pts, masks, _ = predict(g, keep, detector, group, ck["cut"], off)
                    result[index, partner, size, aspect] = measure(
                        pts, masks, z["focal"][size, aspect], z["partner"], partner + 1
                    )
        np.savez_compressed(
            dest / f"{parent}.npz", layouts=ids, metrics=METRICS, scores=result
        )
        draws = np.random.default_rng(154367).integers(
            len(paths), size=(10000, len(paths))
        )
        summary = {}
        for metric, values in zip(
            METRICS, result.transpose(4, 0, 1, 2, 3), strict=True
        ):
            summary[metric] = {
                "cell_means_partner_size_aspect": values.mean(0).tolist(),
                "elongated_minus_ordinary": describe(
                    (values[:, :, :, 1] - values[:, :, :, 0]).mean((1, 2)), draws
                ),
                "large_minus_regular": describe(
                    (values[:, :, 1] - values[:, :, 0]).mean((1, 2)), draws
                ),
                "with_partner_minus_alone": describe(
                    (values[:, 1] - values[:, 0]).mean((1, 2)), draws
                ),
            }
        report[parent] = summary
    (dest / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("folder", "refs", "models", "grouping", "detectors", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--device", default="cuda")
    score(**vars(p.parse_args()))
