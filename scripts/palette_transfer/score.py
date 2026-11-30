"""Score frozen detectors on matched palettes and independent replication panels."""

from functools import partial
from palette_transfer.components import masks
import argparse
from pathlib import Path
import numpy as np
import torch
from jepatrain.model import Encoder
from inventory_static.model import read, sha
from instance_discovery.detect import Detector
from cylinder_spacing.score import patch_encoder, score as spacing_score
from layer_readout.train import image_scores, score as material_score


def palette_scores(file, encoder, det, *, mask_readout=None):
    with np.load(file) as z:
        frames = z["frames"].reshape(28, 128, 128, 3)
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        masks = z["reference"]
        refs = [
            masks[p, n * (n - 1) // 2 : n * (n + 1) // 2]
            for p in range(4)
            for n in range(7)
        ]
        return np.asarray(
            image_scores(frames, z, keep, refs, encoder, det, mask_readout=mask_readout)
        ).reshape(2, 4, 7, 5)


def run(data, out, device):
    out.mkdir(parents=True, exist_ok=True)
    lock = read(Path(__file__).with_name("lock.json"))
    selected = lock["selected"]
    assert selected in ("wide", "narrow")
    files = {}
    for panel in ("box", "cylinder", "spacing", "dominant", "dispersed"):
        m = data / panel / "manifest.json"
        assert sha(m) == lock[panel]
        rows = read(m)
        assert len(rows) == len({row[0] for row in rows}) == 128
        assert all(sha(m.parent / row[0]) == row[1] for row in rows)
        files[panel] = rows
    assert len({row[0] for rows in files.values() for row in rows}) == 640
    for seed in (0, 1):
        for i, source in enumerate(("wide", "narrow", "random", "cores")):
            if source == "random":
                torch.manual_seed(196811 + seed)
                encoder = Encoder(dim=384, depth=0, heads=6).to(device).eval()
            else:
                encoder = patch_encoder(data, seed, lock, device)
            checkpoint = selected if source == "cores" else source
            readout = partial(masks, split=True) if source == "cores" else None
            f = data / f"plain{seed}-{checkpoint}.pt"
            assert sha(f) == lock[f.name]
            ck = torch.load(f, map_location=device, weights_only=True)
            assert ck["seed"] == seed and ck["layer"] == "early"
            det = Detector().to(device).eval()
            det.load_state_dict(ck["detector"])
            arrays = {}
            done = 0
            for panel, rows in files.items():
                vals = []
                for row in rows:
                    f = data / panel / row[0]
                    if panel in ("box", "cylinder"):
                        v = palette_scores(f, encoder, det, mask_readout=readout)
                    elif panel == "spacing":
                        v = spacing_score(f, row[2], encoder, det, mask_readout=readout)
                    else:
                        v = material_score(f, panel, encoder, det, mask_readout=readout)
                    vals.append(v)
                    done += 1
                    if done % 32 == 0:
                        print("palette_step", (seed * 4 + i) * 640 + done, flush=True)
                x = np.asarray(vals)
                if panel in ("box", "cylinder"):
                    arrays[panel + "_palette"] = x
                    x = x[:, :, 0]
                arrays[panel] = x
                arrays[panel + "_ids"] = [int(Path(row[0]).stem) for row in rows]
            np.savez_compressed(out / f"plain{seed}-{source}.npz", **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
