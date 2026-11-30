"""Keep the focal pixels fixed while removing the two nearest or farthest pieces."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_material.exact import render_stocks
from inventory_static.model import read
from motion_grouping.analyze import describe
from motion_grouping.footprints import difference
from palette_transfer.components import masks
from small_piece.thin_start import start


@torch.inference_mode()
def run(root, weights):
    lock = read(Path("scripts/small_piece/thin-lock.json"))
    models = []
    for seed in (0, 1):
        enc = patch_encoder(weights, seed, lock, "cpu")
        dets = {}
        for arm in ("ordinary", "small"):
            d = Detector().eval()
            ck = torch.load(
                root / "results" / f"plain{seed}-{arm}.pt",
                map_location="cpu",
                weights_only=True,
            )
            assert ck["lock"] == lock
            d.load_state_dict(ck["detector"])
            dets[arm] = d
        models.append((enc, dets))
    scores = {(s, arm): [] for s in (0, 1) for arm in ("ordinary", "small")}
    ids = []
    for cell in range(4):
        folder = root / "heldout-six" / f"cell-{cell}"
        for row in read(folder / "manifest.json")["rows"]:
            sid = row["seed"]
            (base, centers, _, small), _, _ = start(sid, cell, 6, row["near"])
            parts = list(zip(centers, small, strict=True))
            with np.load(folder / f"{sid}.npz") as z:
                full = z["images"][1]
                truth = z["objects"][1]
                focal = truth[-1]
                distance = distance_transform_edt(~focal)
                order = np.argsort(
                    [distance[m].min() for m in truth[:-1]], kind="stable"
                )
                groups = [
                    [parts[j] for j in sorted(idx)]
                    for idx in (order[:-2], order[2:], [])
                ]
                sets = [g + [parts[-1]] for g in groups] + groups
                images, _ = render_stocks(base, 0.018, sets)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                for im, background in zip(images[:3], images[3:], strict=True):
                    assert np.array_equal(difference(im, background) & keep, focal)
                    assert np.array_equal(im[focal], full[focal])
                imgs = np.concatenate([full[None], images[:3]])
                for s, (enc, dets) in enumerate(models):
                    grid = frame_grid(view(imgs, "gray"), z, enc)
                    for arm, d in dets.items():
                        result = [
                            match(masks((p >= 0.5) & keep, True), focal[None])
                            for p in d(grid).sigmoid()[:, 0].numpy()
                        ]
                        scores[s, arm].append(result)
            ids.append(sid)
    draws = np.concatenate(
        [
            x * 32 + np.random.default_rng(285992 + x).integers(32, size=(10000, 32))
            for x in range(4)
        ],
        axis=1,
    )
    summary = {}
    for (s, arm), v in scores.items():
        a = np.array(v)
        with np.load(root / "results" / f"plain{s}-{arm}.npz") as archive:
            assert np.array_equal(ids, archive["six_ids"]) and np.array_equal(
                a[:, 0], archive["six"][:, 1, 0]
            )
        tag = f"{s}_{arm}"
        panels = ("all_six", "remove_farthest", "remove_nearest", "alone")
        summary[tag] = {
            k: dict(
                rate=describe(a[:, j], draws),
                change_from_six=describe(a[:, j] - a[:, 0], draws),
            )
            for j, k in enumerate(panels)
        }
        summary[tag]["nearest_minus_farthest"] = describe(a[:, 2] - a[:, 1], draws)
        print(tag, a.sum(0).tolist(), flush=True)
    (root / "clutter-trace.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    run(**vars(p.parse_args()))
