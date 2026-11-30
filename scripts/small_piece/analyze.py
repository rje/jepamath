"""Evaluate a registered small-object stratum with complete-layout bootstrap sampling."""

import argparse, json
from pathlib import Path
import numpy as np
from geometry_lesson.pixel_baseline import reference
from layer_readout.analyze import compare_seed
from small_piece.train import ARMS

FAMILIES = ("dominant", "dispersed")


def extract(root):
    arrays = {}
    for k in FAMILIES:
        rows = []
        ids = []
        for manifest in sorted((root / k).glob("cell-*/manifest.json")):
            for row in json.loads(manifest.read_text())["rows"]:
                ids.append(row["seed"])
                with np.load(manifest.parent / f'{row["seed"]}.npz') as z:
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    vals = []
                    for j, im in enumerate(z["frames"].reshape(-1, 128, 128, 3)):
                        masks = reference(z, k, j, im, keep)
                        vals.append(masks.sum((1, 2)).min())
                    rows.append(vals)
        arrays[k] = np.array(rows)
        arrays[k + "_ids"] = ids
        assert arrays[k].shape == (128, 10) and np.array_equal(
            arrays[k][:, ::2], arrays[k][:, 1::2]
        )
    np.savez_compressed(root / "small-areas.npz", **arrays)


def interval(sums, denom, draws):
    totals = np.zeros(len(draws[0]), float)
    weights = totals.copy()
    for k, ix in enumerate(draws):
        totals += sums[k][ix].sum(1)
        weights += denom[k][ix].sum(1)
    assert weights.min() > 0
    return [
        float(sums.sum() / denom.sum()),
        *np.quantile(totals / weights, [0.025, 0.975]).tolist(),
    ]


def analyze(root):
    rng = np.random.default_rng(187031)
    draws = rng.integers(128, size=(2, 10000, 128))
    reports = {}
    with np.load(root / "small-areas.npz") as areas:
        size = np.stack([areas[k] for k in FAMILIES])
        counts = np.tile([3, 4], 5)
        eligible = size < np.where(counts == 3, 46, 42)
        for seed in (0, 1):
            full = compare_seed(root, seed, *ARMS, draws[0])
            correct = {}
            for arm in ARMS:
                with np.load(root / "results" / f"plain{seed}-{arm}.npz") as z:
                    for k in FAMILIES:
                        assert np.array_equal(z[k + "_ids"], areas[k + "_ids"])
                    x = np.stack([z[k][:, 0] for k in FAMILIES])
                    q, p, m = np.moveaxis(x[..., :3], -1, 0)
                    correct[arm] = (q == p) & (m == q)
            strata = {}
            for name, mask in (
                ("pooled", eligible),
                ("three", eligible & (counts == 3)),
                ("four", eligible & (counts == 4)),
            ):
                denom = mask.sum(2)
                a, b = [(mask & correct[arm]).sum(2) for arm in ARMS]
                strata[name] = dict(
                    images=int(denom.sum()),
                    layouts=int((denom > 0).sum()),
                    ordinary=interval(a, denom, draws),
                    small=interval(b, denom, draws),
                    gain=interval(b - a, denom, draws),
                )
            gain = strata["pooled"]["gain"]
            full.update(
                small_piece_strata=strata,
                primary_pass=gain[0] >= 0.1 and gain[1] > 0,
                retention_pass=all(
                    full[k][cam]["gain"][1] >= -0.05
                    for k, cam in (
                        ("box", "color"),
                        ("cylinder", "color"),
                        ("material", "color"),
                        ("material", "gray"),
                    )
                ),
            )
            reports[seed] = full
            print(
                seed,
                strata["pooled"],
                full["primary_pass"],
                full["retention_pass"],
                full["absolute"],
                flush=True,
            )
    (root / "summary.json").write_text(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["extract", "analyze"])
    args = p.parse_args()
    (extract if args.action == "extract" else analyze)(args.root)
