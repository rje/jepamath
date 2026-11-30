"""Extract learned-region evidence and image-only motion targets for isolated new proposals."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from motion_grouping.footprints import motion_target
from palette_transfer.components import masks
from pixel_detail.local_contrast import ContrastRefiner, contrast_channels
from pixel_detail.train import inputs

FEATURES = (
    "area",
    "rgb_foreground_mean",
    "rgb_foreground_max",
    "rgb_center_max",
    "neutral_foreground_max",
    "neutral_center_max",
    "luma_contrast_mean",
    "rgb_contrast_mean",
    "incumbent_distance",
)


def ious(a, b):
    if not len(a):
        return np.empty((0, len(b)))
    aa = a.reshape(len(a), -1).astype(float)
    bb = b.reshape(len(b), -1).astype(float)
    inter = aa @ bb.T
    return inter / np.maximum(1, aa.sum(1)[:, None] + bb.sum(1) - inter)


def proposals(normal, rgb, neutral_map, color_map, contrast, truth):
    # Each motion target is a separate physical region. Disjoint truth masks
    # prevent a >=0.5 IoU match to two distinct pieces absent an exact tie.
    incumbents = normal.any(0)
    valid = ious(normal, truth)
    known = (valid >= 0.5).any(0)
    distances = (
        distance_transform_edt(~incumbents)
        if incumbents.any()
        else np.full(incumbents.shape, 181.0)
    )
    records = []
    for p in rgb:
        area = p.sum()
        if area > 21 or (p & incumbents).any():
            continue
        overlap = ious(p[None], truth)[0]
        j = overlap.argmax()
        hit = bool(overlap[j] >= 0.5 and not known[j])
        feat = [
            area,
            color_map[0][p].mean(),
            color_map[0][p].max(),
            color_map[1][p].max(),
            neutral_map[0][p].max(),
            neutral_map[1][p].max(),
            contrast[1][p].mean(),
            contrast[2][p].mean(),
            distances[p].min(),
        ]
        records.append((feat, hit, float(overlap[j])))
    return records


@torch.inference_mode()
def run(home, out, seed, split, backgrounds=False):
    weights = home / "conservation-confirm/trace-input"
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    pix = read(Path("scripts/pixel_detail/lock.json"))
    fit = read(Path("scripts/pixel_detail/paint-lock.json"))
    enc = patch_encoder(weights, seed, prior, "cpu")
    det = Detector().eval()
    f = home / "tiny-piece/results" / f"plain{seed}-small.pt"
    assert sha(f) == pix[f.name]
    det.load_state_dict(
        torch.load(f, map_location="cpu", weights_only=True)["detector"]
    )
    heads = {}
    for k in ("neutral", "rgb"):
        f = home / "local-detail/results" / f"plain{seed}-{k}.pt"
        ck = torch.load(f, map_location="cpu", weights_only=True)
        assert ck["mode"] == k and ck["seed"] == seed and ck["paint_lock"] == fit
        h = ContrastRefiner().eval()
        h.load_state_dict(ck["refiner"])
        heads[k] = h
    root = home / ("proposal-backgrounds" if backgrounds else "paint-motion") / split
    ids = []
    samples = []
    y = []
    overlap = []
    variants = []
    metadata = []
    for f in sorted(root.glob("cell-*/manifest.json")):
        for row in read(f)["rows"]:
            sid = row["seed"]
            metadata.append(sid)
            with np.load(f.parent / f"{sid}.npz") as z:
                versions = (
                    [
                        size + "_" + tray
                        for size in row["sizes"]
                        for tray in ("original", "changed")
                    ]
                    if backgrounds
                    else ["low", "high"]
                )
                imgs = np.stack([z[k][0, 0] for k in versions])
                base, _ = inputs(view(imgs, "gray"), z, enc, det, "cpu")
                ch = contrast_channels(imgs, z, "cpu")
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                maps = {k: h(base, ch, k).sigmoid().numpy() for k, h in heads.items()}
                for j, k in enumerate(versions):
                    clips = z[k]
                    true = np.stack([motion_target(c) for c in clips])
                    assert not (true.sum(0) > 1).any()
                    n = maps["neutral"][j]
                    r = maps["rgb"][j]
                    pred = masks((n[0] >= 0.5) & keep, True)
                    alt = masks((r[0] >= 0.5) & keep, True)
                    for feat, target, iou in proposals(
                        pred, alt, n, r, ch[j].numpy(), true
                    ):
                        ids.append(sid)
                        samples.append(feat)
                        y.append(target)
                        overlap.append(iou)
                        variants.append(k)
    want = len(set(metadata))
    assert want == len(metadata) and (
        backgrounds or want == (256 if split == "fit" else 32)
    )
    ids = np.array(ids, dtype=int)
    y = np.array(y, dtype=bool)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / f"{split}-{seed}.npz",
        ids=ids,
        features=np.asarray(samples).reshape(-1, len(FEATURES)),
        labels=y,
        iou=overlap,
        variants=variants,
        all_ids=metadata,
        names=FEATURES,
    )
    rec = dict(
        layouts=want,
        positive=int(y.sum()),
        negative=int((~y).sum()),
        positive_layouts=len(set(ids[y])),
        negative_layouts=len(set(ids[~y])),
    )
    (out / f"{split}-{seed}.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(rec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("split", choices=("fit", "pilot"))
    p.add_argument("--backgrounds", action="store_true")
    run(**vars(p.parse_args()))
