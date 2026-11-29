"""Check native future encoding against independent prototypes before held-out inference."""

import argparse
import json
from pathlib import Path

import numpy as np
from model import PANELS, load, sample, score


def run(refs, out):
    result = {}
    for parent in ("plain0", "plain1"):
        nets = load(refs / parent, "cpu")
        result[parent] = {}
        for j, key in enumerate(PANELS):
            d = np.stack(
                [
                    score(sample("dev", j, i), nets, "cpu", None, targets_only=True)
                    for i in range(24)
                ]
            )
            hit = (0.5 + 0.5 * np.sign(d) * [-1, 1]).mean(0)
            result[parent][key] = hit.tolist()
            print(parent, key, hit, flush=True)
    (out / "target-control.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("refs", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.refs, a.out)
