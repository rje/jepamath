"""Align four offset foreground maps for tiny pieces before applying the frozen mask rule."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from palette_transfer.components import masks


def shifted(a, y, x):
    pad = [(y, 0), (x, 0)] + [(0, 0)] * (a.ndim - 2)
    return np.pad(a, pad, mode="edge")[:128, :128]


def score_map(prob, keep, truth):
    pred = masks((prob >= 0.5) & keep, True)
    return [
        match(pred, truth[-1:]),
        int(len(pred) == 6 and match(pred, truth) == 6),
        int(len(pred) == 6),
    ]


@torch.inference_mode()
def run(root, weights):
    lock = read(Path("scripts/small_piece/thin-lock.json"))
    old = read(Path("scripts/perimeter_edit/lock.json"))
    models = {}
    for s in (0, 1):
        enc = patch_encoder(weights, s, lock, "cpu")
        dets = {}
        for arm in ("wide", "ordinary", "small"):
            f = (weights if arm == "wide" else root / "results") / f"plain{s}-{arm}.pt"
            if arm == "wide":
                assert sha(f) == old[f.name]
            ck = torch.load(f, weights_only=True, map_location="cpu")
            if arm != "wide":
                assert ck["lock"] == lock
            d = Detector().eval()
            d.load_state_dict(ck["detector"])
            dets[arm] = d
        models[s] = (enc, dets)
    results = {(s, arm): [] for s, (_, dets) in models.items() for arm in dets}
    ids = []
    complete_coverage = []
    for f in sorted((root / "heldout-six").glob("cell-*/manifest.json")):
        for row in read(f)["rows"]:
            ids.append(row["seed"])
            with np.load(f.parent / f"{row['seed']}.npz") as z:
                ims = view(z["images"], "gray")
                box = z["box"].repeat(8, 0).repeat(8, 1)
                keep = box & ~z["hopper"]
                maps = {k: [] for k in results}
                support = []
                for y, x in ((0, 0), (0, 4), (4, 0), (4, 4)):
                    info = {k: shifted(z[k], y, x) for k in ("ring", "hopper")}
                    info["box"] = shifted(box, y, x)[4::8, 4::8]
                    moved = np.stack([shifted(im, y, x) for im in ims])
                    active = info["box"].repeat(8, 0).repeat(8, 1) & ~info["hopper"]
                    valid = np.zeros_like(keep)
                    valid[: 128 - y, : 128 - x] = active[y:, x:]
                    support.append(valid)
                    for s, (enc, dets) in models.items():
                        grid = frame_grid(moved, info, enc)
                        for arm, d in dets.items():
                            p = d(grid).sigmoid()[:, 0].numpy()
                            aligned = np.zeros_like(p)
                            aligned[:, : 128 - y, : 128 - x] = p[:, y:, x:]
                            maps[s, arm].append(aligned)
                support = np.asarray(support)
                assert np.array_equal(support[0], keep)
                complete_coverage.append(
                    [bool(support[:, focal].all()) for focal in z["ref"]]
                )
                for k, phases in maps.items():
                    union = (np.array(phases) * support[:, None]).sum(0) / np.maximum(
                        1, support.sum(0)
                    )
                    views = [
                        np.where(v[None], p, phases[0])
                        for v, p in zip(support, phases, strict=True)
                    ] + [union]
                    results[k].append(
                        [
                            [
                                score_map(p, keep, ref)
                                for p, ref in zip(ps, z["objects"], strict=True)
                            ]
                            for ps in views
                        ]
                    )
    draws = np.concatenate(
        [
            np.random.default_rng(286739 + c).integers(c * 32, c * 32 + 32, (10000, 32))
            for c in range(4)
        ],
        axis=1,
    )
    summary = dict(coverage=np.sum(complete_coverage, axis=0).tolist(), systems={})
    for (s, arm), scores in results.items():
        a = np.asarray(scores)
        assert a.shape == (128, 5, 2, 3)
        if arm != "wide":
            with np.load(root / "results" / f"plain{s}-{arm}.npz") as z:
                assert np.array_equal(z["six_ids"], ids) and np.array_equal(
                    a[:, 0], z["six"]
                )
        by = {}
        for i, size in enumerate(("large", "thin")):
            by[size] = {}
            for j, metric in enumerate(("focal", "complete", "exact_tally")):
                v = a[:, :, i, j]
                by[size][metric] = dict(
                    identity=describe(v[:, 0], draws),
                    mean_map=describe(v[:, -1], draws),
                    change=describe(v[:, -1] - v[:, 0], draws),
                    phase_rates=v[:, :4].mean(0).tolist(),
                    disagreement=describe(v[:, :4].max(1) != v[:, :4].min(1), draws),
                )
        summary["systems"][f"{s}_{arm}"] = by
        print(
            s,
            arm,
            by["thin"]["focal"]["change"],
            by["large"]["complete"]["change"],
            flush=True,
        )
    (root / "phase-trace.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    run(**vars(p.parse_args()))
