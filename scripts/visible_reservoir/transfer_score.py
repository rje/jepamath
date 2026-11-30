"""Freeze the counting pipeline and exchange both references between reciprocal movies."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from set_comparison.train import Comparator, embed
from visible_reservoir.train import cache


def movies(panel, total):
    rows = []
    names = []
    pairs = []
    for cell in range(4):
        folder = panel / f"cell-{cell}"
        records = read(folder / "manifest.json")["rows"]
        assert len(records) == 16
        rng = np.random.default_rng([289256, cell, total])
        pairs.extend((16 * cell + rng.permutation(16)).reshape(8, 2))
        for row in records:
            path = folder / f"{row['seed']}.npz"
            with np.load(path) as z:
                main = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                fg = abs(z["frames"].astype(np.int16) - z["empty"]).max(-1) > 10
                occ = fg[:, z["hopper"]].sum(1) >= 8
                assert occ.tolist() == row["side_order"]
                counts = []
                for f in fg:
                    ix, _ = label(f & main, np.ones((3, 3)))
                    counts.append(int((np.bincount(ix.ravel())[1:] >= 3).sum()))
                assert np.array_equal(counts, total - occ.astype(int))
                assert row["min_core"] >= 8 and row["min_path"] >= 8
            names.append(str(path.resolve()))
            rows.append(counts)
    assert len(set(names)) == len(names)
    return names, np.array(rows), np.array(pairs)


def measure(distances, counts, pairs, draws):
    values = {}
    indices = np.arange(len(counts))
    partner = indices.copy()
    partner[pairs[:, 0]], partner[pairs[:, 1]] = pairs[:, 1], pairs[:, 0]
    for key, other in (("same", indices), ("exchanged", partner)):
        distances_ab = distances[indices, other]
        eq = counts[:, :2, None] == counts[other, None, 2:]
        assert np.all(eq.sum(-1) == 1)
        margin = np.where(eq, -distances_ab, distances_ab).sum(-1)
        credit = (margin > 0) + 0.5 * (margin == 0)
        high = counts[:, :2] == counts.max(1, keepdims=True)
        values[key] = credit.mean(1)[pairs].mean(1)
        for direction, mask in (("higher", high), ("lower", ~high)):
            values[f"{key}_{direction}"] = credit[mask][pairs].mean(1)
    values["exchanged_minus_same"] = values["exchanged"] - values["same"]
    return {k: describe(v, draws) for k, v in values.items()}


@torch.inference_mode()
def run(root, study, weights):
    lock = read(Path("scripts/visible_reservoir/lock.json"))
    old_lock = read(study / "results" / "weights.json")
    rng = np.random.default_rng(289248)
    draws = np.concatenate(
        [rng.integers(8 * c, 8 * c + 8, (10000, 8)) for c in range(4)], axis=1
    )
    report = {}
    for total in (4, 5, 6):
        folder = root / "scenes" / f"total-{total}"
        names, counts, pairs = movies(folder, total)
        systems = {}
        for s in (0, 1):
            enc = patch_encoder(weights, s, lock, "cpu")
            det = Detector().eval()
            n = f"plain{s}-wide.pt"
            assert sha(weights / n) == lock[n]
            det.load_state_dict(
                torch.load(weights / n, map_location="cpu", weights_only=True)[
                    "detector"
                ]
            )
            x, v, _ = cache(folder, names, enc, det)
            tallies = v.sum(-1).numpy()
            distances = abs(tallies[:, None, :2, None] - tallies[None, :, None, 2:])
            systems[f"{s}_tally"] = measure(distances, counts, pairs, draws)
            for arm in ("side", "varied"):
                h = Comparator("sum").eval()
                f = (
                    study / "results" if arm == "side" else weights
                ) / f"plain{s}-{arm}.pt"
                assert sha(f) == old_lock[f.name]
                h.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
                unit = embed(h, (x, v)).double()
                raw = h.set_net((h.object_net(x) * v[..., None]).sum(-2)).double()
                for kind, em in (("unit", unit), ("raw", raw)):
                    d = torch.cdist(em[:, None, :2], em[None, :, 2:]).numpy()
                    systems[f"{s}_{arm}_{kind}"] = measure(d, counts, pairs, draws)
            v = systems[f"{s}_side_raw"]
            print(
                total,
                s,
                v["same"],
                v["exchanged"],
                v["exchanged_minus_same"],
                flush=True,
            )
        report[total] = dict(
            systems=systems,
            pair_ids=[[int(Path(names[j]).stem) for j in pair] for pair in pairs],
        )
    (root / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "study", "weights"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
