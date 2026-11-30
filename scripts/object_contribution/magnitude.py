"""Decompose the learned squared distance into radial and angular parts on archived choices."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read
from set_comparison.train import Comparator, objects


def parts(query, bank):
    q = query[:, :, None, None, :]
    b = bank[:, None, :, :, :]
    actual = (q - b).square().sum(-1)
    qnorm = q.norm(dim=-1)
    bnorm = b.norm(dim=-1)
    radial = (qnorm - bnorm).square()
    angle = (q / qnorm[..., None] - b / bnorm[..., None]).square().sum(-1)
    weighted = qnorm * bnorm * angle
    assert torch.allclose(actual, radial + weighted, atol=1e-9, rtol=1e-9)
    return dict(
        raw=actual, length_only=radial, weighted_angle=weighted, normalized=angle
    )


@torch.inference_mode()
def run(root, six, weights, old, shared):
    result = {}
    for seed in (0, 1):
        enc = patch_encoder(
            weights, seed, read(Path("scripts/quantity_lesson/lock.json")), "cpu"
        )
        det = Detector().eval()
        det.load_state_dict(
            torch.load(
                weights / f"plain{seed}-wide.pt", map_location="cpu", weights_only=True
            )["detector"]
        )
        models = {}
        for arm in ("branch", "shared", "varied", "initial", "shuffled"):
            torch.manual_seed(218939 + seed)
            h = Comparator("sum").eval()
            if arm != "initial":
                folder = {
                    "branch": shared,
                    "shared": shared,
                    "varied": old,
                    "shuffled": root,
                }[arm]
                h.load_state_dict(
                    torch.load(
                        folder / "results" / f"plain{seed}-{arm}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
            models[arm] = h
        result[seed] = {}
        for name, offsets, src in (("primary", (0, 1, 2), root), ("six", (2, 3), six)):
            banks = []
            ids = []
            for fam in ("dominant", "dispersed"):
                seq = []
                group_ids = []
                for m in sorted((src / "test" / fam).glob("cell-*/manifest.json")):
                    for rec in read(m)["rows"][:8]:
                        group_ids.append(rec["seed"])
                        with np.load(m.parent / f"{rec['seed']}.npz") as z:
                            seq.extend(
                                objects(
                                    z["frames"][list(offsets)].reshape(-1, 128, 128, 3),
                                    z,
                                    enc,
                                    det,
                                )
                            )
                x = pad_sequence(seq, batch_first=True)
                counts = torch.tensor([len(v) for v in seq])
                valid = torch.arange(x.shape[1]) < counts[:, None]
                banks.append(
                    {
                        k: h.set_net((h.object_net(x) * valid[..., None]).sum(1))
                        .double()
                        .reshape(32, len(offsets), 5, 2, -1)
                        for k, h in models.items()
                    }
                )
                ids.append(group_ids)
            systems = {}
            with np.load(root / "results" / f"{name}-{seed}.npz") as archive:
                where = np.array(
                    [
                        np.flatnonzero(archive["left_ids"] == sid).item()
                        for sid in ids[0]
                    ]
                )
                assert np.array_equal(archive["right_ids"][where], ids[1])
                for arm in models:
                    scores = {
                        k: []
                        for k in ("raw", "length_only", "weighted_angle", "normalized")
                    }
                    mismatches = {"raw": 0, "normalized": 0}
                    for i, a in enumerate(offsets):
                        for j, b in enumerate(offsets):
                            if abs(a - b) != 1:
                                continue
                            role = int(b > a)
                            for dr in (0, 1):
                                q = banks[dr][arm][:, i, :, role]
                                bank = banks[1 - dr][arm][:, j]
                                for rule, dist in parts(q, bank).items():
                                    d = dist.mean(-2)
                                    margin = (d[..., 1] - d[..., 0]).numpy() * (
                                        2 * role - 1
                                    )
                                    hit = (margin > 0) + 0.5 * (margin == 0)
                                    scores[rule].append(hit)
                                    if rule in mismatches:
                                        v = archive[f"{arm}_{rule}_detected_{a}_{b}"][
                                            where, dr, :, role
                                        ] * (2 * role - 1)
                                        mismatches[rule] += int(
                                            np.count_nonzero(
                                                hit != ((v > 0) + 0.5 * (v == 0))
                                            )
                                        )
                    systems[arm] = dict(
                        accuracy={k: float(np.mean(v)) for k, v in scores.items()},
                        archive_mismatches=mismatches,
                        choices=np.asarray(scores["raw"]).size,
                    )
            result[seed][name] = systems
            print(seed, name, systems["varied"], flush=True)
    (root / "magnitude.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "six", "weights", "old", "shared"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
