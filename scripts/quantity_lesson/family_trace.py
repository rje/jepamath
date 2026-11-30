"""Compare bank materials at fixed embeddings using disjoint pairs within each cell."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from motion_grouping.analyze import describe
from set_comparison.train import bank_margins


def run(root):
    rng = np.random.default_rng(225236)
    draw = np.concatenate(
        [rng.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], axis=1
    )
    other = np.arange(128).reshape(-1, 2)[:, ::-1].reshape(-1).copy()
    result = {}
    for name, offsets in (("primary", (0, 1, 2)), ("six", (2, 3))):
        result[name] = {}
        for seed in (0, 1):
            with np.load(root / "scores" / f"{name}-{seed}.npz") as z:
                models = {}
                for arm in ("narrow", "varied"):
                    for regions in ("detected", "reference"):
                        tag = arm + "_" + regions
                        x, y = [
                            torch.from_numpy(z[tag + "_" + side + "_embedding"])
                            for side in ("left", "right")
                        ]
                        by_material = {}
                        for method in ("across", "within"):
                            hits = []
                            for ia, a in enumerate(offsets):
                                for ib, b in enumerate(offsets):
                                    if abs(a - b) != 1:
                                        continue
                                    role = int(b > a)
                                    margin = (
                                        z[f"{tag}_{a}_{b}"]
                                        if method == "across"
                                        else torch.stack(
                                            [
                                                bank_margins(v[:, ia], v[other, ib])
                                                for v in (x, y)
                                            ],
                                            dim=1,
                                        ).numpy()
                                    )
                                    m = margin[..., role] * (2 * role - 1)
                                    hits.append(((m > 0) + 0.5 * (m == 0)).mean((1, 2)))
                            by_material[method] = (
                                np.mean(hits, axis=0).reshape(-1, 2).mean(1)
                            )
                        models[tag] = {
                            k: describe(v, draw) for k, v in by_material.items()
                        }
                        models[tag]["within_minus_across"] = describe(
                            by_material["within"] - by_material["across"], draw
                        )
                result[name][seed] = models
    (root / "family-trace.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
