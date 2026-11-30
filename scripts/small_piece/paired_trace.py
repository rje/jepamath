"""Check whether shrinking one visible piece changes its recovery on matched pilot images."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from palette_transfer.components import masks


@torch.inference_mode()
def run(pilot, weights, output):
    lock = read(Path("scripts/perimeter_edit/lock.json"))
    manifests = [
        read(pilot / "small" / f"cell-{c}" / "manifest.json") for c in range(4)
    ]
    rng = np.random.default_rng(280314)
    offsets = np.cumsum([0] + [len(m["rows"]) for m in manifests])
    draws = np.concatenate(
        [
            rng.integers(lo, hi, (10000, hi - lo))
            for lo, hi in zip(offsets[:-1], offsets[1:])
            if hi > lo
        ],
        axis=1,
    )
    rows = [row for m in manifests for row in m["rows"]]
    assert rows
    audits = [v for row in rows for arm in row["checks"] for v in arm["measures"]]
    areas = np.asarray([r["areas"] for r in rows])
    out = dict(
        layouts=len(rows),
        candidates=len(rows) + sum(sum(m["rejections"].values()) for m in manifests),
        clips_per_arm=sum(r["objects"] for r in rows),
        areas=[np.percentile(v, [0, 50, 100]).tolist() for v in areas.T],
        min_iou=min(v["iou"] for v in audits),
        min_core=min(v["min_core"] for v in audits),
        seeds={},
    )
    for seed in (0, 1):
        enc = patch_encoder(weights, seed, lock, "cpu")
        net = Detector().eval()
        name = f"plain{seed}-wide.pt"
        assert sha(weights / name) == lock[name]
        net.load_state_dict(
            torch.load(weights / name, map_location="cpu", weights_only=True)[
                "detector"
            ]
        )
        hit = []
        for cell, manifest in enumerate(manifests):
            for row in manifest["rows"]:
                pair = []
                for arm in ("ordinary", "small"):
                    p = pilot / arm / f"cell-{cell}" / f"{row['seed']}.npz"
                    with np.load(p) as z:
                        im = z["clips"][:1, 0]
                        features = frame_grid(view(im, "gray"), z, enc)
                        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                        pred = masks(
                            (net(features).sigmoid()[0, 0].numpy() >= 0.5) & keep, True
                        )
                        ref = z["reference"]
                        focal = ref[row["focal"] : row["focal"] + 1]
                        pair.append(
                            [
                                match(pred, focal),
                                int(len(pred) == len(ref) == match(pred, ref)),
                            ]
                        )
                hit.append(pair)
        a = np.asarray(hit)
        result = {}
        for j, key in enumerate(("focal", "all_pieces")):
            result[key] = dict(
                ordinary=describe(a[:, 0, j], draws),
                small=describe(a[:, 1, j], draws),
                change=describe(a[:, 1, j] - a[:, 0, j], draws),
                bands={
                    str(lo): int(
                        a[(areas[:, 1] >= lo) & (areas[:, 1] <= hi), 1, j].sum()
                    )
                    for lo, hi in ((11, 19), (20, 29))
                },
            )
        out["seeds"][seed] = result
    output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("pilot", "weights", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
