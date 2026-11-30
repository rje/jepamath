"""Fit paired video-only detectors and evaluate both on the same six-piece scenes."""

import argparse
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import frame_grid, match
from inventory_static.model import read
from palette_transfer.components import masks
from small_piece.train import train_pair


@torch.inference_mode()
def score(file, panel, encoder, detector):
    assert panel == "six"
    with np.load(file) as z:
        grid = frame_grid(view(z["images"], "gray"), z, encoder)
        probs = detector(grid).sigmoid()[:, 0].cpu().numpy()
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        results = []
        for p, truth in zip(probs, z["objects"], strict=True):
            assert len(truth) == 6
            pred = masks((p >= 0.5) & keep, True)
            results.append(
                [
                    match(pred, truth[-1:]),
                    int(len(pred) == 6 and match(pred, truth) == 6),
                    int(len(pred) == 6),
                ]
            )
        return results


def run(data, out, device):
    lock = read(Path(__file__).with_name("thin-lock.json"))
    train_pair(
        data,
        out,
        device,
        lock,
        ("ordinary", "small"),
        lambda seed: patch_encoder(data, seed, lock, device),
        shared_extra=("wide",),
        panels=("six",),
        score_panel=score,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
