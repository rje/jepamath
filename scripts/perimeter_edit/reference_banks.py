"""Replay matched edits while changing only the material composition of the reference banks."""

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from metric_geometry.score import vectors
from set_comparison.train import Comparator, objects


def outcomes(m):
    base, grown, added = np.moveaxis(m, -1, 0)

    def hit(x):
        return (x > 0) + 0.5 * (x == 0)

    return dict(
        order=hit(grown - added),
        enlarged_five=hit(grown),
        added_six=hit(-added),
        both=hit(grown) * hit(-added),
        both_five=hit(grown) * hit(added),
        both_six=hit(-grown) * hit(-added),
    )


def evaluate(em, rows, original):
    em = em.reshape(128, 16, -1)
    result = {}
    for rule, embedding in (("raw", em), ("normalized", F.normalize(em, dim=-1))):
        observed = {k: [] for k in ("opposing", "same", "balanced")}
        expected = []
        for i, (cell, rank, family, sid) in enumerate(rows):
            query = embedding[i, :6]
            # One five-image reference bank for each candidate quantity per donor layout.
            banks = embedding[32 * cell : 32 * (cell + 1), 6:].reshape(32, 5, 2, -1)
            dist = (
                (query[:, None, None, None, :] - banks[None, :, :, :, :])
                .square()
                .sum(-1)
                .mean(2)
            )
            margins = (dist[..., 1] - dist[..., 0]).T.reshape(16, 2, 2, 3).numpy()
            fam_index = i % 2
            expected.append(margins[rank, 1 - fam_index])
            # Use two distinct donor ranks from this camera, excluding the query and its reciprocal.
            pairs = np.array(list(permutations([j for j in range(16) if j != rank], 2)))
            a, b = pairs.T
            for tag, fa, fb in (
                ("opposing", 1 - fam_index, 1 - fam_index),
                ("same", fam_index, fam_index),
                ("balanced", fam_index, 1 - fam_index),
            ):
                m = (margins[a, fa] + margins[b, fb]) / 2
                observed[tag].append(
                    {k: float(v.mean()) for k, v in outcomes(m).items()}
                )
        expected = np.array(expected)
        baseline = original[
            "varied_raw_detected" if rule == "raw" else "varied_detected"
        ]
        flips = int(np.count_nonzero(np.sign(expected) != np.sign(baseline)))
        result[rule] = dict(
            archive_choice_disagreements=flips, archive_choice_count=baseline.size
        )
        for tag, data in observed.items():
            result[rule][tag] = {
                k: float(np.mean([row[k] for row in data])) for k in data[0]
            }
    return result


@torch.inference_mode()
def run(root):
    data = root / "trace-input"
    lock = read(Path("scripts/perimeter_edit/lock.json"))
    assert all(sha(data / n) == expected for n, expected in lock.items())
    rows = sorted(read(data / "rows.json"))
    assert len(rows) == 128 and all(
        (v[0], v[1], v[2]) == (i // 32, (i // 2) % 16, ("dispersed", "dominant")[i % 2])
        for i, v in enumerate(rows)
    )
    report = {}
    for seed in (0, 1):
        enc = patch_encoder(data, seed, lock, "cpu")
        det = Detector().eval()
        det.load_state_dict(
            torch.load(
                data / f"plain{seed}-wide.pt", map_location="cpu", weights_only=True
            )["detector"]
        )
        head = Comparator("sum").eval()
        head.load_state_dict(
            torch.load(
                data / f"plain{seed}-varied.pt", weights_only=True, map_location="cpu"
            )
        )
        descriptors = []
        for *_, sid in rows:
            with np.load(data / f"{sid}.npz") as z:
                images = np.concatenate(
                    [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
                )
                descriptors.extend(objects(images, z, enc, det))
        x = pad_sequence(descriptors, batch_first=True)
        valid = (
            torch.arange(x.shape[1])
            < torch.tensor([len(v) for v in descriptors])[:, None]
        )
        em = vectors(head, (x, valid))
        with np.load(root / "length-replay/results" / f"plain{seed}.npz") as archive:
            assert np.array_equal(archive["ids"], [v[3] for v in rows])
            report[seed] = evaluate(em, rows, archive)
        print(seed, report[seed], flush=True)
    (root / "reference-banks.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
