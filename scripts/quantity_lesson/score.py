"""Test the frozen range curricula with detected regions and independently verified regions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from set_comparison.train import Comparator, bank_margins, embed, tally_margins
from set_trace.trace import panel


def compare(left, right, offsets, margin):
    answers = {}
    for a, source in enumerate(offsets):
        for b, bank in enumerate(offsets):
            if abs(source - bank) <= 1:
                answers[f"{source}_{bank}"] = (
                    torch.stack(
                        (
                            margin(left[:, a], right[:, b]),
                            margin(right[:, a], left[:, b]),
                        ),
                        dim=1,
                    )
                    .cpu()
                    .numpy()
                )
    return answers


@torch.inference_mode()
def run(data, out, device):
    lock = read(Path(__file__).with_name("score-lock.json"))
    assert all(sha(data / path) == h for path, h in lock.items())
    out.mkdir(exist_ok=True, parents=True)
    for seed in (0, 1):
        enc = patch_encoder(data, seed, lock, device)
        det = Detector().to(device).eval()
        det.load_state_dict(
            torch.load(
                data / f"plain{seed}-wide.pt", weights_only=True, map_location=device
            )["detector"]
        )
        for index, (name, offsets) in enumerate(
            (("primary", (0, 1, 2)), ("six", (2, 3)))
        ):
            base = data / name
            banks = [
                panel(base / family, enc, det, offsets)
                for family in ("dominant", "dispersed")
            ]
            assert all(len(set(b[3])) == 128 for b in banks)
            vals = {"left_ids": banks[0][3], "right_ids": banks[1][3]}

            def record(label, x, y, metric):
                for pair, margins in compare(x, y, offsets, metric).items():
                    vals[f"{label}_{pair}"] = margins

            for i, k in enumerate(("tally", "oracle")):
                counts = [torch.as_tensor(b[2][..., i], device=device) for b in banks]
                record(k, *counts, tally_margins)
            for arm in ("narrow", "varied"):
                head = Comparator("sum").to(device).eval()
                head.load_state_dict(
                    torch.load(
                        data / f"plain{seed}-{arm}.pt",
                        weights_only=True,
                        map_location=device,
                    )
                )
                for kind, label in enumerate(("detected", "reference")):
                    x, y = [embed(head, b[kind]) for b in banks]
                    record(arm + "_" + label, x, y, bank_margins)
                    vals[f"{arm}_{label}_left_embedding"] = x.cpu().numpy()
                    vals[f"{arm}_{label}_right_embedding"] = y.cpu().numpy()
            for i, side in enumerate(("left", "right")):
                vals[side + "_counts"] = banks[i][2]
            np.savez_compressed(out / f"{name}-{seed}.npz", **vals)
            print("quantity_eval", 1 + 2 * seed + index, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
