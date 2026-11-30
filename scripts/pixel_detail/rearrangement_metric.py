"""Measure whether distances weighted by same-stock rearrangement transfer across movies."""

import argparse
import json
from pathlib import Path

import numpy as np
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes


def halves(z):
    occ = z["occupancy"].reshape(-1, 2, 2)
    assert np.all(occ.sum(2) == 1)
    ordered = np.take_along_axis(
        z["embedding"].reshape(-1, 2, 2, 32), occ.argsort(2)[..., None], axis=2
    )
    return ordered[:, 0], ordered[:, 1]


def transform(a, b):
    v = (a - b).reshape(-1, 32)
    cov = v.T @ v / len(v)
    reg = 0.8 * cov + 0.2 * np.trace(cov) / 32 * np.eye(32)
    vals, vec = np.linalg.eigh(reg)
    assert vals.min() > 0
    return (vec / np.sqrt(vals)) @ vec.T


def run(root):
    report = {}
    for s in (0, 1):
        with np.load(root / "data" / f"fit-{s}.npz") as z:
            a, b = halves(z)
            rng = np.random.default_rng(318296)
            shuffled = np.where(rng.integers(2, size=(len(a), 1, 1)), b[:, ::-1], b)
            projection = {
                "baseline": np.eye(32),
                "shuffled": transform(a, shuffled),
                "matched": transform(a, b),
            }
        with np.load(root / "data" / f"held-{s}.npz") as z:
            a, b = halves(z)
        with np.load(root / "data" / f"edit-{s}.npz") as z:
            em = z["embedding"]
        rng = np.random.default_rng(302761)
        draws = np.concatenate(
            [rng.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], axis=1
        )
        stat = lambda x: describe(x.reshape(64, -1).mean(1), draws)
        by = {}
        scores = {}
        for k, w in projection.items():
            same = np.square((a - b) @ w).sum(-1)
            other = np.square((a - b[:, ::-1]) @ w).sum(-1)
            x = em @ w
            q = x[:, :6].reshape(128, 2, 3, 32)
            bank = x[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32)
            dist = (
                np.square(q[:, :, :, None, None, :] - bank[:, None, None])
                .sum(-1)
                .mean(-2)
            )
            margin = dist[..., 1] - dist[..., 0]
            if k == "baseline":
                with np.load(
                    root.parent / "mask-completion/count-transfer" / f"seed-{s}.npz"
                ) as old:
                    assert np.array_equal(np.sign(margin), np.sign(old["completion"]))
            scores[k] = outcomes(margin)
            by[k] = dict(
                held_ratio=float(same.mean() / other.mean()),
                held_matching=float(((same < other) + 0.5 * (same == other)).mean()),
                edits={
                    m: stat(scores[k][m])
                    for m in ("both", "enlarged_five", "added_six", "order")
                },
            )
        effects = {
            k: {
                m: stat(scores["matched"][m] - scores[k][m])
                for m in ("both", "enlarged_five", "added_six")
            }
            for k in ("baseline", "shuffled")
        }
        c = effects["baseline"]
        passed = (
            c["both"][0] >= 0.05
            and c["both"][1] > 0
            and min(c[k][1] for k in ("enlarged_five", "added_six")) > -0.05
            and effects["shuffled"]["both"][0] > 0
        )
        report[s] = dict(methods=by, effects=effects, passed=passed)
        print(
            s,
            [
                (k, round(v["held_ratio"], 3), v["edits"]["both"][0])
                for k, v in by.items()
            ],
            effects["baseline"]["both"],
            passed,
        )
    (root / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
