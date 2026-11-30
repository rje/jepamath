"""Trace missed thin masks and test one frozen hysteresis readout on paired scenes."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_propagation, label
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, match
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from palette_transfer.components import CONNECT, masks
from pixel_detail.train import Refiner, inputs


@torch.inference_mode()
def run(panel, weights, parents, refiners, out, archive=None):
    paths = [
        f.parent / f"{r['seed']}.npz"
        for f in sorted(panel.glob("cell-*/manifest.json"))
        for r in read(f)["rows"]
    ]
    assert len(set(paths)) == 128
    ids = [int(f.stem) for f in paths]
    lock = read(Path("scripts/pixel_detail/lock.json"))
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    draws = np.concatenate(
        [
            np.random.default_rng(292861 + c).integers(
                c * 32, (c + 1) * 32, (10000, 32)
            )
            for c in range(4)
        ],
        axis=1,
    )
    report = {}
    for s in (0, 1):
        enc = patch_encoder(weights, s, prior, "cpu")
        det = Detector().eval()
        f = parents / f"plain{s}-small.pt"
        assert sha(f) == lock[f.name]
        det.load_state_dict(
            torch.load(f, map_location="cpu", weights_only=True)["detector"]
        )
        f = refiners / f"plain{s}-native.pt"
        ck = torch.load(f, map_location="cpu", weights_only=True)
        assert ck["seed"] == s and ck["mode"] == "native" and ck["lock"] == lock
        head = Refiner().eval()
        head.load_state_dict(ck["refiner"])
        outcomes = {k: [] for k in ("original", "grown")}
        reasons = Counter()
        for path in paths:
            with np.load(path) as z:
                frames = np.concatenate((z["images"], z["empty"][None]))
                base, im = inputs(view(frames, "gray"), z, enc, det, "cpu")
                probs = head(base, im).sigmoid()[:, 0].numpy()
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                support = (probs >= 0.5) & keep
                grow = np.stack(
                    [
                        binary_propagation(p, structure=CONNECT, mask=(f >= 0.3) & keep)
                        for p, f in zip(support, probs, strict=True)
                    ]
                )
                for k, flags in (("original", support), ("grown", grow)):
                    rec = []
                    for i, (fg, truth) in enumerate(
                        zip(flags[:2], z["objects"], strict=True)
                    ):
                        pred = masks(fg, True)
                        hit = match(pred, truth[-1:])
                        rec.extend(
                            [
                                hit,
                                int(len(pred) == 6 and match(pred, truth) == 6),
                                int(len(pred) == 6),
                            ]
                        )
                        if k == "original" and i == 1 and not hit:
                            ix, n = label(fg, CONNECT)
                            overlap = np.unique(ix[truth[-1]])
                            candidates = overlap[overlap != 0]
                            if not len(candidates):
                                reasons["no_foreground_on_focal"] += 1
                            elif np.bincount(ix.ravel())[candidates].max() < 8:
                                reasons["discarded_small_components"] += 1
                            else:
                                reasons["retained_region_low_iou"] += 1
                    rec.append(int(len(masks(flags[2], True)) == 0))
                    outcomes[k].append(rec)
        old, new = (np.asarray(outcomes[k]) for k in ("original", "grown"))
        if archive:
            with np.load(archive / f"plain{s}.npz") as z:
                order = [ids.index(int(i)) for i in z["ids"]]
                assert np.array_equal(old[order, :6].reshape(128, 2, 3), z["native"])
        assert sum(reasons.values()) == 128 - old[:, 3].sum()
        metrics = {
            k: dict(
                original=describe(old[:, j], draws),
                grown=describe(new[:, j], draws),
                change=describe(new[:, j] - old[:, j], draws),
            )
            for j, k in enumerate(
                (
                    "large_focal",
                    "large_complete",
                    "large_tally",
                    "thin_focal",
                    "thin_complete",
                    "thin_tally",
                    "blank",
                )
            )
        }
        d = metrics["thin_focal"]["change"]
        report[s] = dict(
            reasons=reasons,
            metrics=metrics,
            screen=d[0] >= 0.05
            and d[1] > 0
            and min(metrics[k]["change"][0] for k in ("large_complete", "blank"))
            >= -0.05,
        )
        print(s, reasons, d, report[s]["screen"], flush=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("panel", "weights", "parents", "refiners", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--archive", type=Path)
    run(**vars(p.parse_args()))
