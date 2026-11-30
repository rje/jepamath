"""Estimate the effect of narrower spacing in otherwise matched cylinder video lessons."""

import argparse
from pathlib import Path
import numpy as np
import torch
from jepatrain.model import Encoder
from cylinder_spacing.score import score, patch_encoder, Detector
from small_piece.train import train_pair
from inventory_static.model import read, sha

ARMS = ("wide", "narrow")


def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))

    manifest = data / "spacing/manifest.json"
    assert sha(manifest) == lock["spacing"]
    files = read(manifest)
    assert len(files) == len({n for n, h, j in files}) == 128
    assert all(sha(manifest.parent / n) == h and 1 <= j <= 4 for n, h, j in files)
    for feature_source in ("pretrained", "random"):
        progress_base = 0 if feature_source == "pretrained" else 22000
        folder = out if feature_source == "pretrained" else out / "random"

        def encoder(seed):
            if feature_source == "pretrained":
                return patch_encoder(data, seed, lock, device)
            torch.manual_seed(196811 + seed)
            return Encoder(dim=384, depth=0, heads=6).to(device).eval()

        train_pair(
            data, folder, device, lock, ARMS, encoder, progress_base=progress_base
        )
        for seed in (0, 1):
            enc = encoder(seed)
            for i, arm in enumerate(ARMS):
                model = Detector().to(device).eval()
                saved = torch.load(
                    folder / f"plain{seed}-{arm}.pt",
                    map_location=device,
                    weights_only=True,
                )
                assert saved["layer"] == "early" and saved["lock"] == lock
                model.load_state_dict(saved["detector"])
                results = []
                for n, h, j in files:
                    results.append(score(manifest.parent / n, j, enc, model))
                    if len(results) % 32 == 0:
                        print(
                            "small_step",
                            progress_base + 20000 + (2 * seed + i) * 128 + len(results),
                            flush=True,
                        )
                np.savez_compressed(
                    folder / f"plain{seed}-{arm}-spacing.npz",
                    ids=[int(Path(n).stem) for n, h, j in files],
                    scores=np.asarray(results),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
