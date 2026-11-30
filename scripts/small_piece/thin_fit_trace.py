"""Locate the first loss of thin-piece recovery across fitting and unseen scenes."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_static.model import read, sha
from palette_transfer.components import masks


def scenes(root, panel):
    names = {"fit": "fit", "same_counts": "thin-confirm", "six": "heldout-six"}
    for f in sorted((root / names[panel]).glob("cell-*/manifest.json")):
        for r in read(f)["rows"]:
            name = f"{r['seed']}.npz"
            if panel == "fit":
                for arm in ("ordinary", "small"):
                    with np.load(root / "fit" / arm / f.parent.name / name) as z:
                        ref = z["reference"]
                        yield (
                            r,
                            arm,
                            z,
                            z["clips"][0, 0],
                            ref[-1],
                            float(ref[-1].sum() / ref.sum()),
                        )
            else:
                with np.load(f.parent / name) as z:
                    for j, arm in enumerate(("ordinary", "small")):
                        yield r, arm, z, z["images"][j], z["ref"][j], None


@torch.inference_mode()
def run(root, weights):
    lock = read(Path("scripts/small_piece/thin-lock.json"))
    result = {}
    for s in (0, 1):
        dets = {}
        enc = patch_encoder(weights, s, lock, "cpu")
        for key in ("ordinary", "small"):
            f = root / "results" / f"plain{s}-{key}.pt"
            d = Detector().eval()
            checkpoint = torch.load(f, weights_only=True, map_location="cpu")
            assert checkpoint["lock"] == lock
            d.load_state_dict(checkpoint["detector"])
            dets[key] = d
        result[s] = {}
        for panel in ("fit", "same_counts", "six"):
            a = {}
            for row, size, z, im, focal, share in scenes(root, panel):
                grid = frame_grid(
                    np.concatenate(
                        [view(im[None], cond) for cond in ("gray", "color")]
                    ),
                    z,
                    enc,
                )
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                key = (row["seed"], size)
                a[key] = dict(
                    seed=row["seed"],
                    size=size,
                    n=row["count"],
                    near=row["near"],
                    share=share,
                )
                for arm, d in dets.items():
                    probs = d(grid).sigmoid()[:, 0].numpy()
                    for camera, p in zip(("gray", "color"), probs):
                        plane = (p >= 0.5) & keep
                        pred = masks(plane, True)
                        hit = match(pred, focal[None])
                        a[key][arm + "_" + camera] = [
                            hit,
                            float(p[focal].mean()),
                            float(p[focal].max()),
                            float(plane[focal].mean()),
                        ]
            if panel == "six":
                for arm in dets:
                    with np.load(root / "results" / f"plain{s}-{arm}.npz") as z:
                        assert all(
                            z["six"][i, j, 0] == a[int(sid), size][arm + "_gray"][0]
                            for i, sid in enumerate(z["six_ids"])
                            for j, size in enumerate(("ordinary", "small"))
                        )
            report = {}
            for size in ("small", "ordinary"):
                v = [q for (sid, k), q in a.items() if k == size]
                assert len(v) == (256 if panel == "fit" else 128)
                stats = {}
                for arm in dets:
                    for camera in ("gray", "color"):
                        k = arm + "_" + camera
                        data = np.array([q[k] for q in v])
                        hit, pavg, peak, coverage = data.T
                        stats[k] = dict(
                            n=len(hit),
                            matches=int(hit.sum()),
                            mean_foreground_on_piece=float(pavg.mean()),
                            miss_no_foreground=int(((hit == 0) & (peak < 0.5)).sum()),
                            mean_fraction_above_threshold=float(coverage.mean()),
                        )
                if panel == "fit":
                    stats["median_piece_share"] = float(
                        np.median([q["share"] for q in v])
                    )
                report[size] = stats
            print(
                s,
                panel,
                [
                    (k, report["small"][k]["matches"])
                    for k in (
                        "ordinary_gray",
                        "small_gray",
                        "ordinary_color",
                        "small_color",
                    )
                ],
                flush=True,
            )
            result[s][panel] = report
            (root / f"fit-trace-{s}-{panel}.json").write_text(
                json.dumps(list(a.values())) + "\n"
            )
    (root / "fit-trace.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    run(**vars(p.parse_args()))
