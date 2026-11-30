"""Score two fixed readouts on each frozen detector's identical foreground."""

import argparse
from pathlib import Path
import numpy as np
import torch

from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_static.model import read, sha
from jepatrain.model import Encoder
from palette_transfer.components import masks


@torch.inference_mode()
def score_group(z, neighbor, enc, head):
    frames = z["frames"]
    truth = z["reference"]
    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
    scores = np.empty((2, 4, 4, 2, 6), dtype=np.int32)
    for c, camera in enumerate(("color", "gray")):
        grids = frame_grid(view(frames.reshape(-1, 128, 128, 3), camera), z, enc)
        fg = (head(grids).sigmoid()[:, 0].cpu().numpy() >= 0.5).reshape(
            4, 4, 128, 128
        ) & keep
        for p in range(4):
            for j, n in enumerate((5, 5, 6, 6)):
                refs = truth[p, j, :n]
                for split in (0, 1):
                    reg = masks(fg[p, j], split=bool(split))
                    union = reg.any(0)
                    joined = any(
                        m[refs[0]].mean() >= 0.5 and m[refs[neighbor]].mean() >= 0.5
                        for m in reg
                    )
                    missing = sum(union[m].mean() < 0.5 for m in refs)
                    extra = sum(not (m & refs.any(0)).any() for m in reg)
                    scores[c, p, j, split] = (
                        n,
                        len(reg),
                        match(reg, refs),
                        joined,
                        missing,
                        extra,
                    )
    return scores


def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    assert sha(data / "manifest.json") == lock["manifest.json"]
    rows = read(data / "manifest.json")
    assert len({n for n, _, _ in rows}) == len(rows) == 128
    assert all(sha(data / n) == digest for n, digest, _ in rows)
    out.mkdir(parents=True, exist_ok=True)
    for s in (0, 1):
        for i, arm in enumerate(("fixed", "varied", "random")):
            if arm == "random":
                torch.manual_seed(196811 + s)
                enc = Encoder(dim=384, depth=0, heads=6).to(device).eval()
            else:
                enc = patch_encoder(data, s, lock, device)
            f = data / f"plain{s}-{arm}.pt"
            assert sha(f) == lock[f.name]
            head = Detector().to(device).eval()
            head.load_state_dict(
                torch.load(f, map_location=device, weights_only=True)["detector"]
            )
            scores = []
            for name, _, neighbor in rows:
                with np.load(data / name) as z:
                    scores.append(score_group(z, neighbor, enc, head))
                if len(scores) % 16 == 0:
                    print("cross_step", (s * 3 + i) * 128 + len(scores), flush=True)
            np.savez_compressed(
                out / f"plain{s}-{arm}.npz",
                scores=scores,
                ids=[int(Path(n).stem) for n, _, _ in rows],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
