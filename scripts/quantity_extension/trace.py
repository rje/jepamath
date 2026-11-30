"""Repeat cross-construction judgments with an independently verified region partition."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read
from quantity_extension.score import paired_banks
from set_comparison.train import bank_margins, embed
from set_trace.trace import heads, panel


def answers(margins, counts):
    correct = []
    eligible = []
    for a, b in ((0, 1), (1, 0), (1, 2), (2, 1)):
        role = int(b > a)
        adjusted = margins[:, :, a, b, :, role] * (2 * role - 1)
        correct.append((adjusted > 0) + 0.5 * (adjusted == 0))
        mask = []
        for direct in (0, 1):
            q, bank = counts[direct], counts[1 - direct]
            bank_ok = (bank[:, b] == np.array([3 + b, 4 + b])).all((1, 2))
            mask.append((q[:, a, :, role] == 3 + a + role) & bank_ok[:, None])
        eligible.append(np.stack(mask, 1))
    return np.stack(correct), np.stack(eligible)


@torch.inference_mode()
def run(root, trained, weights):
    lock = read(Path("scripts/set_comparison/lock.json"))
    summary = {}
    for seed in (0, 1):
        enc = patch_encoder(weights, seed, lock, "cpu")
        det = Detector().eval()
        det.load_state_dict(
            torch.load(
                weights / f"plain{seed}-wide.pt", weights_only=True, map_location="cpu"
            )["detector"]
        )
        banks = [
            panel(root / "test" / family, enc, det)
            for family in ("dominant", "dispersed")
        ]
        head = heads(seed, trained)["sum"]
        target = root / f"trace-{seed}.npz"
        entries = {}
        counts = [bank[2][..., 0] for bank in banks]
        for kind, name in enumerate(("predicted", "reference")):
            left, right = [embed(head, bank[kind]) for bank in banks]
            margins = torch.stack(
                (
                    paired_banks(left, right, bank_margins),
                    paired_banks(right, left, bank_margins),
                ),
                1,
            ).numpy()
            entries[name], selected = answers(margins, counts)
        np.savez_compressed(
            target, **entries, selected=selected, left=banks[0][3], right=banks[1][3]
        )
        summary[seed] = dict(
            predicted=float(entries["predicted"].mean()),
            reference=float(entries["reference"].mean()),
            all_tallies_correct=float(selected.mean()),
            selected_accuracy=float(entries["predicted"][selected].mean())
            if selected.any()
            else None,
        )
        print(seed, summary[seed], flush=True)
    (root / "trace-summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "trained", "weights"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
