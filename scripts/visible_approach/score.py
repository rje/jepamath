"""Evaluate aligned, repeated and unrelated histories at a fixed final image."""

import argparse
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_static.model import read, sha
from motion_grouping.footprints import motion_target
from palette_transfer.components import masks

METHODS = ("still", "repeated", "aligned", "mismatch", "carry")


def partition(foreground, motion):
    core = masks(foreground & motion)
    if len(core) != 1:
        return masks(foreground, split=True)
    return np.concatenate((core, masks(foreground & ~core[0], split=True)))


def measurements(reg, refs, neighbor):
    union = reg.any(0)
    joined = any(
        m[refs[0]].mean() >= 0.5 and m[refs[neighbor]].mean() >= 0.5 for m in reg
    )
    return (
        len(refs),
        len(reg),
        match(reg, refs),
        int(joined),
        sum(union[t].mean() < 0.5 for t in refs),
    )


@torch.inference_mode()
def score(z, donor, enc, det, cam, neighbor):
    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
    frames = view(z["frames"], cam)
    fg = (
        det(frame_grid(frames[[0, -1]], z, enc)).sigmoid()[:, 0].cpu().numpy() >= 0.5
    ) & keep
    wrong = motion_target(view(donor["frames"], cam)[::-1])
    right = motion_target(frames[::-1])
    repeat = motion_target(np.repeat(frames[-1:], 9, 0))
    preds = [
        masks(fg[-1], True),
        partition(fg[-1], repeat),
        partition(fg[-1], right),
        partition(fg[-1], wrong),
        masks(fg[0], True),
    ]
    assert np.array_equal(preds[0], preds[1])
    return np.array([measurements(pred, z["reference"], neighbor) for pred in preds])


def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    arm, cam, _ = lock["candidate"].split("_")
    cam = "color" if cam == "RGB" else cam
    assert sha(data / "manifest.json") == lock["manifest.json"]
    rows = read(data / "manifest.json")
    names = {row[0] for row in rows}
    assert len(rows) == len(names) == 128 and {row[3] for row in rows} == names
    for name, digest, _, donor in rows:
        assert sha(data / name) == digest and name != donor
        x, y = [int(Path(n).stem) - 213000000 for n in (name, donor)]
        assert x // 10000 == y // 10000 and x % 8 == y % 8
    out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        enc = patch_encoder(data, s, lock, device)
        f = data / f"plain{s}-{arm}.pt"
        assert sha(f) == lock[f.name]
        head = Detector().to(device).eval()
        head.load_state_dict(
            torch.load(f, map_location=device, weights_only=True)["detector"]
        )
        values = []
        for name, _, neighbor, donor in rows:
            with np.load(data / name) as z, np.load(data / donor) as wrong:
                values.append(score(z, wrong, enc, head, cam, neighbor))
            if len(values) % 16 == 0:
                print("approach_step", 128 * s + len(values), flush=True)
        np.savez_compressed(
            out / f"plain{s}.npz",
            scores=values,
            ids=[int(Path(row[0]).stem) for row in rows],
            donors=[int(Path(row[3]).stem) for row in rows],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
