"""Build visually anchored crop targets from independent object motion in RGB video."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from scipy.ndimage import label, find_objects
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from motion_grouping.footprints import difference, motion_target
from palette_transfer.components import masks, CONNECT
from pixel_detail.local_contrast import ContrastRefiner, contrast_channels
from pixel_detail.train import inputs

SIDE = 17


def load_detectors(home, seed):
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    pix = read(Path("scripts/pixel_detail/lock.json"))
    fit = read(Path("scripts/pixel_detail/paint-lock.json"))
    enc = patch_encoder(home / "conservation-confirm/trace-input", seed, prior, "cpu")
    det = Detector().eval()
    f = home / "tiny-piece/results" / f"plain{seed}-small.pt"
    assert sha(f) == pix[f.name]
    det.load_state_dict(
        torch.load(f, map_location="cpu", weights_only=True)["detector"]
    )
    heads = {}
    for mode in ("neutral", "rgb"):
        ck = torch.load(
            home / f"local-detail/results/plain{seed}-{mode}.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert ck["mode"] == mode and ck["seed"] == seed and ck["paint_lock"] == fit
        net = ContrastRefiner().eval()
        net.load_state_dict(ck["refiner"])
        heads[mode] = net
    return enc, det, heads


@torch.inference_mode()
def maps(images, z, nets):
    enc, det, heads = nets
    parent, _ = inputs(view(images, "gray"), z, enc, det, "cpu")
    chans = contrast_channels(images, z, "cpu")
    return {k: h(parent, chans, k).sigmoid()[:, 0].numpy() for k, h in heads.items()}


def candidates(image, keep, prob):
    parts, _ = label((prob >= 0.5) & keep, CONNECT)
    for idx, bounds in enumerate(find_objects(parts), 1):
        region = parts[bounds] == idx
        if region.sum() > 21:
            continue
        # A deterministic midpoint allows the same crop on videos and single images.
        origin = [
            min(max((s.start + s.stop - 1) // 2 - SIDE // 2, 0), dim - SIDE)
            for s, dim in zip(bounds, keep.shape, strict=True)
        ]
        box = tuple(slice(t, t + SIDE) for t in origin)
        seed = parts[box] == idx
        if seed.sum() != region.sum():
            continue
        x = np.concatenate(
            [
                np.moveaxis(image[box], -1, 0),
                np.rint(255 * prob[box])[None].astype(np.uint8),
                255 * seed[None].astype(np.uint8),
            ]
        )
        yield box, seed, x


def references(clips, empty, keep, t):
    stationary = [motion_target(v) for v in clips[:-1]]
    focal = clips[-1]
    a, b = (k for k in (0, 4, 8) if k != t)
    moving = difference(focal[t], focal[a]) & difference(focal[t], focal[b])
    visible = difference(focal[t], empty) & ~np.logical_or.reduce(stationary)
    union = (moving | visible).sum()
    if (
        moving.sum() < 8
        or (moving & ~keep).any()
        or not union
        or (moving & visible).sum() / union < 0.95
    ):
        return None
    return np.stack([*stationary, moving])


def build(home, out, seed, split):
    nets = load_detectors(home, seed)
    rows, xs, ys = [], [], []
    for m in sorted((home / "paint-motion" / split).glob("cell-*/manifest.json")):
        for row in read(m)["rows"]:
            with np.load(m.parent / f"{row['seed']}.npz") as z:
                clips = [z[k] for k in ("low", "high")]
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                images = np.stack([v[-1, t] for v in clips for t in (0, 4, 8)])
                probs = maps(images, z, nets)
                for i, image in enumerate(images):
                    t = (0, 4, 8)[i % 3]
                    truth = references(clips[i // 3], z["empty"], keep, t)
                    if truth is None:
                        continue
                    normal = masks((probs["neutral"][i] >= 0.5) & keep, True).any(0)
                    for box, proposal, x in candidates(image, keep, probs["rgb"][i]):
                        overlaps = (truth[(slice(None), *box)] & proposal).sum((1, 2))
                        if (overlaps > 0).sum() > 1:
                            continue
                        j = int(overlaps.argmax())
                        y = truth[j][box] if overlaps[j] else np.zeros_like(proposal)
                        if overlaps[j] and y.sum() != truth[j].sum():
                            continue
                        partial = bool(
                            overlaps[j]
                            and (
                                overlaps[j] / (proposal | y).sum() < 0.5
                                or proposal.sum() < 8
                            )
                        )
                        eligible = not (normal[box] & proposal).any()
                        rows.append(
                            (
                                row["seed"],
                                i,
                                j if overlaps[j] else -1,
                                partial,
                                eligible,
                            )
                        )
                        xs.append(x)
                        ys.append(y)
    rows = np.asarray(rows, dtype=np.int64)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / f"{split}-{seed}.npz", x=np.stack(xs), y=np.stack(ys), rows=rows
    )
    for key, group in (
        ("all partial", rows[:, 3] == 1),
        ("eligible partial", (rows[:, 3] * rows[:, 4]) == 1),
        ("eligible background", (rows[:, 2] == -1) & (rows[:, 4] == 1)),
    ):
        print(
            seed,
            split,
            key,
            int(group.sum()),
            "crops from",
            len(set(rows[group, 0])),
            "layouts",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("split", choices=("pilot", "fit"))
    build(**vars(p.parse_args()))
