"""Score learned completion of visually proposed regions in entire six-piece scenes."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from instance_discovery.detect import match
from inventory_static.model import read
from motion_grouping.analyze import describe
from palette_transfer.components import CONNECT, masks
from pixel_detail.completion_data import candidates, load_detectors, maps
from pixel_detail.completion_eval import anchored, load_head
from pixel_detail.small_proposals import add_regions

MODES = ("frozen", "dilation", "geometry", "appearance")


def integrate(normal, old, candidates_, pred, keep):
    regions = list(old)
    occ = old.any(0)
    # Keep neutral detections. An isolated RGB region may grow in place, or a
    # previously subthreshold fragment may form a new isolated detection.
    for idx in sorted(
        range(len(candidates_)), key=lambda i: -candidates_[i][1].sum(dtype=int)
    ):
        box, seed, _ = candidates_[idx]
        new = anchored(pred[idx] & keep[box], seed)
        if (
            not 8 <= new.sum() <= 32
            or new.sum() <= seed.sum()
            or (new & seed).sum() * 2 < seed.sum()
        ):
            continue
        if seed.sum() >= 8:
            owner = next(
                (
                    i
                    for i in range(len(normal), len(regions))
                    if (regions[i][box] & seed).any()
                ),
                None,
            )
            if owner is None or not np.array_equal(regions[owner][box], seed):
                continue
        else:
            owner = None
        occupied = occ[box] & ~(seed if owner is not None else np.zeros_like(seed))
        if (new & occupied).any():
            continue
        plane = np.zeros_like(keep)
        plane[box] = new
        if owner is None:
            regions.append(plane)
        else:
            occ[box] &= ~seed
            regions[owner] = plane
        occ[box] |= new
    return np.asarray(regions, dtype=bool).reshape(-1, *keep.shape)


@torch.inference_mode()
def score(home, panel, result, seed):
    nets = load_detectors(home, seed)
    heads = {mode: load_head(result, seed, mode) for mode in MODES[2:]}
    rec = {mode: [] for mode in MODES}
    ids = []
    for manifest in sorted((panel / "scenes").glob("cell-*/manifest.json")):
        for row in read(manifest):
            sid = row["seed"]
            with np.load(manifest.parent / f"{sid}.npz") as z:
                images = np.concatenate(
                    (z["frames"].reshape(-1, 128, 128, 3), z["blanks"])
                )
                truth = z["objects"]
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                p = maps(images, z, nets)
                frame_rows = {k: [] for k in MODES}
                for i, image in enumerate(images):
                    normal = masks((p["neutral"][i] >= 0.5) & keep, True)
                    rgb = masks((p["rgb"][i] >= 0.5) & keep, True)
                    old = add_regions(normal, rgb, 21)
                    occupied = normal.any(0)
                    sources = [
                        (box, q, x)
                        for box, q, x in candidates(image, keep, p["rgb"][i])
                        if not (q & occupied[box]).any()
                    ]
                    systems = dict.fromkeys(MODES, old)
                    if sources:
                        x = torch.from_numpy(np.stack([v[2] for v in sources]))
                        preds = {
                            "dilation": [
                                binary_dilation(v[1], structure=CONNECT)
                                for v in sources
                            ]
                        }
                        preds.update(
                            {k: head(x, k).numpy() >= 0 for k, head in heads.items()}
                        )
                        systems.update(
                            {
                                k: integrate(normal, old, sources, pred, keep)
                                for k, pred in preds.items()
                            }
                        )
                    for k, regs in systems.items():
                        if i < 16:
                            tr = truth[(i // 4) % 2]
                            hits = match(regs, tr)
                            val = (
                                match(regs, tr[-1:]),
                                int(hits == 6 and len(regs) == 6),
                                len(regs) - hits,
                            )
                        else:
                            val = (0, int(not len(regs)), len(regs))
                        frame_rows[k].append(val)
                ids.append(sid)
                for k in MODES:
                    rec[k].append(frame_rows[k])
    assert len(set(ids)) == len(ids) == 128
    np.savez_compressed(panel / f"completion-{seed}.npz", ids=ids, **rec)


def summarize(root):
    out = {}
    # Preserve camera balance by resampling the 64 independent layouts per camera.
    rng = np.random.default_rng(316237)
    draw = np.concatenate(
        [rng.integers(64 * c, 64 * (c + 1), (10000, 64)) for c in range(4)], axis=1
    )
    shared_ids = None
    for s in (0, 1):
        streams = []
        for bank in (316, 317):
            with np.load(root / str(bank) / f"completion-{s}.npz") as z:
                assert np.all(z["ids"] // 1000000 == bank)
                streams.append(
                    {k: z[k].reshape(4, 32, *z[k].shape[1:]) for k in z.files}
                )
        a = {
            k: np.concatenate([v[k] for v in streams], axis=1).reshape(
                256, *streams[0][k].shape[2:]
            )
            for k in streams[0]
        }
        assert len(set(a["ids"])) == 256
        if shared_ids is not None:
            assert np.array_equal(shared_ids, a["ids"])
        shared_ids = a["ids"]
        systems = {}
        for k in MODES:
            metrics = {}
            for i in range(18):
                name = (
                    f"{('original','changed')[i//8]}_{('large','thin')[(i//4)%2]}_{('orange','green','lavender','pink')[i%4]}"
                    if i < 16
                    else ("original_blank", "changed_blank")[i - 16]
                )
                metrics[name] = {}
                for j, label in enumerate(("focal", "complete", "extra")):
                    metrics[name][label] = describe(a[k][:, i, j], draw)
                    metrics[name]["gain_" + label] = describe(
                        a[k][:, i, j] - a["frozen"][:, i, j], draw
                    )
            effect = metrics["original_thin_orange"]["gain_focal"]
            retention = all(
                metrics[t + "_" + c]["gain_" + met][1] > -0.05
                for t in ("original", "changed")
                for c, met in (
                    ("large_orange", "complete"),
                    ("large_green", "complete"),
                    ("thin_green", "focal"),
                    ("blank", "complete"),
                )
            )
            absolute = all(
                metrics[t + "_thin_" + c]["complete"][1] > 0.75
                for t in ("original", "changed")
                for c in ("orange", "green", "lavender", "pink")
            )
            systems[k] = dict(
                cells=metrics,
                primary=effect[0] >= 0.10 and effect[1] > 0,
                retention=retention,
                absolute=absolute,
            )
            print(s, k, effect, retention, absolute, flush=True)
        out[s] = systems
    (root / "six-summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--bank", type=int)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    if a.bank is None:
        summarize(a.root)
    else:
        score(a.root.parent, a.root / str(a.bank), a.root / "results", a.seed)
