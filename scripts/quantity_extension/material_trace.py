"""Score scalar material cues on the exact same cross-construction queries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from inventory_static.model import read
from quantity_extension.score import paired_banks
from set_comparison.train import tally_margins


def scalar_bank(folder):
    rows = []
    for m in sorted(folder.glob("cell-*/manifest.json")):
        for row in read(m)["rows"]:
            with np.load(m.parent / f"{row['seed']}.npz") as z:
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                mask = (
                    abs(z["frames"].astype(np.int16) - z["empty"]).max(-1) > 10
                ) & keep
            area = mask.sum((-2, -1))
            # Registration guarantees identical material in each pair at every offset.
            assert np.array_equal(area[..., 0], area[..., 1])
            rows.append(area)
    return torch.tensor(np.asarray(rows))


def run(root):
    left, right = [scalar_bank(root / "test" / k) for k in ("dominant", "dispersed")]
    for query, bank in ((left, right), (right, left)):
        margins = paired_banks(query, bank, tally_margins)
        assert torch.all(margins == 0), "two scalar banks should be indistinguishable"
    result = {
        "layouts": len(left) + len(right),
        "area_rule_accuracy": 0.5,
        "tie_fraction": 1.0,
    }
    (root / "material-trace.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
