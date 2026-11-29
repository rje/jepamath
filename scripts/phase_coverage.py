"""Natural early/late adapter inputs and deterministic coverage for ordinary open transfers."""

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from parent_crosscheck import sha, windows as early_windows


def both_windows(q):
    yield from early_windows(q)
    late = q[:, 7:27]
    yield "late_movie", late
    yield "late_still", np.repeat(late[:, -1:], 20, axis=1)


def check_inputs(data, study, m):
    prior = json.loads((data / "manifest.json").read_text())
    if (
        sha(data / "manifest.json") != m["mixed_manifest_sha256"]
        or any(prior[k] != m[k] for k in ("parents", "heads"))
        or [r for r in prior["rows"] if r["split"] == "fit"]
        != [r for r in m["rows"] if r["split"] == "fit"]
    ):
        raise ValueError("Fit groups or frozen source changed")
    if sha(study / "weights.npz") != m["weights_sha256"]:
        raise ValueError("Located true-future weights changed")
    new = [r for r in m["rows"] if r["split"] == "confirm"]
    if (
        len(m["rows"]) != 2816 + 256
        or len({r["seed"] for r in m["rows"]}) != 3072
        or len(new) != 256
    ):
        raise ValueError("Unexpected train or test inventory")
    if any(
        r["family"] != "ordinary"
        or r["light"] != "both"
        or r["seed"] // 1_000_000 != 69
        for r in new
    ) or any(sum(r["cell"] == c for r in new) != 64 for c in range(4)):
        raise ValueError("Fresh ordinary range/cell imbalance")


def start_state(study, m, arm):
    s = m["located"][arm]
    p = study / f"{arm}-located.pt"
    if sha(p) != s["sha256"]:
        raise ValueError("Qualified patch head hash")
    trained = torch.load(p, map_location="cpu", weights_only=True)
    stamp = hashlib.sha256((m["patch_manifest_sha256"] + arm).encode()).hexdigest()
    if trained["step"] != 100000 or trained["stamp"] != stamp or s["stamp"] != stamp:
        raise ValueError("Qualified patch head checkpoint identity")
    return trained["head"]


def combine_phases(train, late_rows):
    device = train["x"].device
    xs = pad_sequence(
        [x.transpose(0, 1) for x, g in late_rows], batch_first=True
    ).transpose(1, 2)
    gs = torch.stack([g for x, g in late_rows])
    if xs.shape != train["x"].shape or gs.shape != train["g"].shape:
        raise ValueError("Late/early feature inventory mismatch")
    train["x"] = torch.cat((train["x"], xs.to(device)))
    train["g"] = torch.cat((train["g"], gs.to(device)))


def phase_offsets(steps, n, device):
    gen = torch.Generator().manual_seed(691411)
    # Eight random positions per minibatch. Offsets select the late feature block for these same layouts.
    assignment = torch.rand(steps, 16, generator=gen).argsort(1) < 8
    return assignment.to(device=device, dtype=torch.long) * n
