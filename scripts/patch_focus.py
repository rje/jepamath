"""Fit-only spatial weights and provenance for matched true-future groups."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from mixed_motion_train import FAMILIES, MotionForecast, evaluate
from paired_future_train import MILESTONES, atomic_json
from parent_crosscheck import sha


def group_weights(queries, box, seed, group):
    settled = queries[:, -4:].mean(axis=1, dtype=np.float32)
    rgb_range = np.ptp(settled, axis=0).mean(axis=-1)
    h, w = rgb_range.shape
    gy, gx = box.shape
    energy = rgb_range.reshape(gy, h // gy, gx, w // gx).mean(axis=(1, 3))[
        box.astype(bool)
    ]
    if not len(energy):
        raise ValueError("Empty training box")
    uniform = np.full_like(energy, 1 / len(energy))
    total = energy.sum()
    w = 0.5 * uniform + 0.5 * (energy / total if total else uniform)
    gen = np.random.Generator(np.random.PCG64([778913, seed, group]))
    return w, gen.permutation(w)


def groups(row):
    return 2 if row["family"] == "crossed" else 1


def make_weights(mixed, out):
    rows = json.loads((mixed / "manifest.json").read_text())["rows"]
    fit = {r["file"]: r for r in rows if r["split"] == "fit"}
    weights = {}
    # The same source bytes supplied to the original mixed run.
    with tarfile.open(mixed / "scenes.tar", "r|") as archive:
        for member in archive:
            row = fit.get(member.name)
            if row is None:
                continue
            content = archive.extractfile(member).read()
            if hashlib.sha256(content).hexdigest() != row["sha256"]:
                raise ValueError("Fit movie checksum")
            with np.load(io.BytesIO(content)) as z:
                prefix = row["light"] + "_" if row["light"] else ""
                q, box = z[prefix + "queries"], z[prefix + "box"]
                width = 3 if row["family"] == "ordinary" else 2
                for j in range(groups(row)):
                    key = f"{row['seed']}_{j}"
                    weights[key] = np.stack(
                        group_weights(
                            q[j * width : (j + 1) * width], box, row["seed"], j
                        )
                    )
            if len(weights) % 256 == 0:
                print("Fit weight groups", len(weights), flush=True)
    if len(weights) != sum(groups(r) for r in fit.values()):
        raise ValueError("Missing or duplicate fit groups")
    np.savez_compressed(out, **weights)


def validate_fit(mixed, focused, focus):
    if sha(mixed / "manifest.json") != focused["mixed_manifest_sha256"]:
        raise ValueError("Original mixed manifest changed")
    original = json.loads((mixed / "manifest.json").read_text())
    if [r for r in focused["rows"] if r["split"] == "fit"] != [
        r for r in original["rows"] if r["split"] == "fit"
    ] or any(focused[k] != original[k] for k in ("parents", "heads")):
        raise ValueError("Mixed training materials changed")
    if sha(focus / "weights.npz") != focused["weights_sha256"]:
        raise ValueError("Fit weight checksum")
    old = {r["seed"] for r in original["rows"]}
    for row in focused["rows"]:
        if row["split"] == "confirm" and (
            row["seed"] in old
            or row["seed"] // 1_000_000
            != {"ordinary": 66, "exact": 67, "crossed": 68}[row["family"]]
        ):
            raise ValueError("Wrong fresh confirmation range")


def attach_weights(focus, m, train):
    with np.load(focus / "weights.npz") as archive:
        expected = 0
        for family in FAMILIES:
            arrays = [
                torch.from_numpy(archive[f"{row['seed']}_{j}"].T.copy())
                for row in m["rows"]
                if row["split"] == "fit" and row["family"] == family
                for j in range(groups(row))
            ]
            expected += len(arrays)
            mask = train[family]["mask"]
            lengths = torch.tensor([len(a) for a in arrays], device=mask.device)
            if not torch.equal(lengths, mask.sum(-1)):
                raise ValueError("Weight tokens and encoder box tokens disagree")
            weights = pad_sequence(arrays, batch_first=True).to(mask.device)
            if not (
                torch.isfinite(weights).all()
                and (weights >= 0).all()
                and torch.allclose(weights.sum(1), torch.ones_like(weights.sum(1)))
                and torch.equal(
                    weights[:, :, 0].sort(1).values, weights[:, :, 1].sort(1).values
                )
            ):
                raise ValueError("Invalid located or permuted vector")
            train[family]["located"] = weights[:, :, 0].contiguous()
            train[family]["permuted"] = weights[:, :, 1].contiguous()
        if expected != len(archive.files):
            raise ValueError("Unexpected fit groups")


def archived(focus, m, out, arm, dim, original, test, stamp):
    source_stamp = hashlib.sha256(
        (m["mixed_manifest_sha256"] + arm).encode()
    ).hexdigest()
    for k in MILESTONES:
        name = f"{arm}-uniform-{k:06d}.pt"
        if sha(focus / name) != m["uniform"][arm][str(k)]:
            raise ValueError("Archived uniform head checksum")
        state = torch.load(focus / name, map_location="cuda", weights_only=True)
        if state["step"] != k or state["stamp"] != source_stamp:
            raise ValueError("Archived uniform head identity")
        path = out / f"uniform-{k:06d}.json"
        if path.exists():
            if json.loads(path.read_text())["stamp"] != stamp:
                raise ValueError("Archived evaluation resume mismatch")
            continue
        head = MotionForecast(dim, original).cuda()
        head.load_state_dict(state["head"])
        atomic_json(path, dict(stamp=stamp, scenes=evaluate(head, test)))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mixed", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    make_weights(a.mixed, a.output)
