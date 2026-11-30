"""Measure how much branch identity each frozen head retains on unseen cylinder trajectories."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read
from redistribution_lesson.train import features
from set_comparison.train import Comparator, embed


@torch.inference_mode()
def run(root, weights):
    books = sorted((root / "pilot").glob("cell-*/manifest.json"))
    rows = [
        str((m.parent / f"{r['seed']}.npz").relative_to(root))
        for m in books
        for r in read(m)["rows"]
    ]
    qty = np.array(
        [[k["count"] for k in r["stocks"]] for m in books for r in read(m)["rows"]]
    )
    assert qty.shape == (16, 8)
    same = qty[:, :, None] == qty[:, None, :]
    diag = np.eye(8, dtype=bool)
    result = {}
    for seed in (0, 1):
        enc = patch_encoder(
            weights, seed, read(Path(__file__).with_name("lock.json")), "cpu"
        )
        det = Detector().eval()
        det.load_state_dict(
            torch.load(
                weights / f"plain{seed}-wide.pt", map_location="cpu", weights_only=True
            )["detector"]
        )
        x, v = features(root, rows, enc, det)
        result[seed] = {}
        for arm in ("initial", "steady", "switched"):
            torch.manual_seed(218939 + seed)
            net = Comparator("sum").eval()
            if arm != "initial":
                net.load_state_dict(
                    torch.load(
                        root / "results" / f"plain{seed}-{arm}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
            emb = embed(net, (x, v)).numpy()
            result[seed][arm] = {}
            for flip in (0, 1):
                totals = []
                for profile in (0, 1):
                    src = emb[:, :, 0, profile]
                    dst = emb[:, :, 1, profile ^ flip]
                    dot = src @ dst.transpose(0, 2, 1)
                    for s in (dot, dot.transpose(0, 2, 1)):
                        margin = s.diagonal(axis1=1, axis2=2)[:, :, None] - s
                        hits = (margin > 0) + 0.5 * (margin == 0)
                        totals.append([hits[same & ~diag].mean(), hits[~same].mean()])
                ss, dd = np.mean(totals, 0)
                result[seed][arm][("steady", "switched")[flip]] = dict(
                    same_quantity=float(ss), different_quantity=float(dd)
                )
    (root / "branch-trace.json").write_text(json.dumps(result, indent=2))
    for s, v in result.items():
        print(s, v)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "weights"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
