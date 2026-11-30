"""Measure how moving one cylinder closer changes a frozen detector's masks."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from appearance.frames import view
from inventory_static.model import read, sha
from jepatrain.model import Encoder
from instance_discovery.detect import Detector, frame_grid, match


@torch.inference_mode()
def score(file, neighbor, enc, det, *, mask_readout=None):
    with np.load(file) as z:
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        scores = []
        for cam in ("color", "gray"):
            pred = (
                det(frame_grid(view(z["frames"], cam), z, enc))
                .sigmoid()[:, 0]
                .cpu()
                .numpy()
                >= 0.5
            )
            rows = []
            for index, (fg, all_refs) in enumerate(
                zip(pred, z["reference"], strict=True)
            ):
                q = 5 + index // 2
                truth = all_refs[:q]
                if mask_readout is None:
                    cc, n = label(fg & keep, np.ones((3, 3)))
                    ids = (
                        np.flatnonzero(
                            np.bincount(cc.ravel(), minlength=n + 1)[1:] >= 8
                        )
                        + 1
                    )
                    masks = np.asarray([cc == i for i in ids], bool).reshape(
                        -1, 128, 128
                    )
                else:
                    masks = mask_readout(fg & keep)
                # One region must cover at least half of each of the two focal reference objects.
                joined = any(
                    (m[truth[0]].mean() >= 0.5) and (m[truth[neighbor]].mean() >= 0.5)
                    for m in masks
                )
                rows.append([q, len(masks), match(masks, truth), int(joined)])
            scores.append(rows)
        return scores


def patch_encoder(data, s, lock, device):
    f = data / f"plain{s}-patch.pt"
    assert sha(f) == lock[f.name]
    enc = Encoder(dim=384, depth=0, heads=6).to(device).eval()
    enc.load_state_dict(torch.load(f, map_location=device, weights_only=True))
    return enc


def run(data, out, device):
    out.mkdir(parents=True, exist_ok=True)
    lock = read(Path(__file__).with_name("lock.json"))
    manifest = data / "manifest.json"
    assert sha(manifest) == lock["manifest.json"]
    files = read(manifest)
    assert len(files) == len({n for n, h, j in files}) == 128
    assert all(sha(data / n) == h and 1 <= j <= 4 for n, h, j in files)
    for s in (0, 1):
        enc = patch_encoder(data, s, lock, device)
        f = data / f"plain{s}-early.pt"
        assert sha(f) == lock[f.name]
        det = Detector().to(device).eval()
        det.load_state_dict(
            torch.load(f, map_location=device, weights_only=True)["detector"]
        )
        rows = []
        for n, h, j in files:
            rows.append(score(data / n, j, enc, det))
            if len(rows) % 16 == 0:
                print("spacing_step", s * 128 + len(rows), flush=True)
        np.savez_compressed(
            out / f"plain{s}.npz",
            scores=np.array(rows),
            ids=[int(Path(n).stem) for n, h, j in files],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
