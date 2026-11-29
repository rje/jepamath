"""Evaluate archived 2,048-layout heads and train the matched 8,192-layout arm."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from context_future_train import ContextResidual, contexts, pack
from paired_future_train import (
    MILESTONES,
    STEPS,
    atomic_json,
    cache_dataset,
    fit_report,
    score,
    train_arm,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(rows):
    fit = [r for r in rows if r["split"] == "fit"]
    tests = [r for r in rows if r["split"] == "test"]
    if (len(fit), len(tests), len({r["seed"] for r in rows}), len(rows)) != (
        8192,
        256,
        8448,
        8448,
    ):
        raise ValueError("Invalid or overlapping train/test inventory")
    for i, row in enumerate(fit):
        if any(row[k] != fit[i % 2048][k] for k in ("start", "hopper", "shadows")):
            raise ValueError("Scene strata changed between matched draws")
    if any(r["seed"] // 1000000 != 64 for r in fit[2048:]) or any(
        r["seed"] // 1000000 != 65 for r in tests
    ):
        raise ValueError("Unexpected new scene range")


@torch.no_grad()
def pack_training(data):
    # Packing the entire set in one operation makes several large temporary GPU tensors.
    x = data["movie"]
    packed = x.new_empty((*x.shape[:-1], 4 * x.shape[-1]))
    for i in range(0, len(x), 64):
        sl = slice(i, i + 64)
        packed[sl] = pack(x[sl], data["still"][sl], data["preaction"][sl], True)
    return {"movie": packed, "visible": data["visible"], "mask": data["mask"]}


def run(data, references, out, parent):
    path = data / parent / "manifest.json"
    manifest = json.loads(path.read_text())
    validate(manifest["rows"])
    if manifest["parent"] != parent:
        raise ValueError("Wrong parent manifest")
    stamp = digest(path)
    raw = cache_dataset(data, references, manifest, "cuda", reference_features=True)
    atomic_json(
        out / "untouched.json",
        dict(
            stamp=stamp, scenes={k: score(None, raw[k]) for k in ("lit", "unshadowed")}
        ),
    )
    torch.set_float32_matmul_precision("high")
    fit = pack_training(raw.pop("fit"))
    sets = contexts(raw, True)
    del raw
    sets["fit"] = fit
    common = {k: v[:512] for k, v in fit.items()}
    for step in MILESTONES:
        head_path = data / f"{parent}-{step}.pt"
        if digest(head_path) != manifest["heads"][parent][str(step)]:
            raise ValueError("Archived original head hash mismatch")
        state = torch.load(head_path, map_location="cuda")
        if state["step"] != step or state["stamp"] != manifest["fit_stamps"][parent]:
            raise ValueError(
                "Archived original head step or training manifest mismatch"
            )
        head = ContextResidual(fit["visible"].shape[-1]).cuda()
        head.load_state_dict(state["head"])
        head.eval()
        atomic_json(
            out / f"small-{step:06}.json",
            dict(
                stamp=stamp,
                scenes={k: score(head, sets[k]) for k in ("lit", "unshadowed")},
                fit_win=fit_report(head, common),
                exact_test={
                    k: fit_report(head, sets[k]) for k in ("lit", "unshadowed")
                },
            ),
        )
    schedule = torch.randint(
        8192, (STEPS, 16), generator=torch.Generator().manual_seed(910251)
    )
    old = torch.randint(
        2048, schedule.shape, generator=torch.Generator().manual_seed(910251)
    )
    if not torch.equal(schedule % 2048, old):
        raise ValueError("The historical optimizer draws failed to reproduce")
    train_arm(
        "expanded",
        0,
        sets,
        schedule.cuda(),
        out,
        stamp,
        head_factory=ContextResidual,
        contrast_loss=True,
        report_fit=common,
    )
    atomic_json(out / "complete.json", dict(stamp=stamp, parent=parent, steps=STEPS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "references", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("parent", choices=("plain0", "plain1"))
    args = parser.parse_args()
    run(args.data, args.references, args.out, args.parent)
