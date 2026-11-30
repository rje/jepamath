"""Teach a shared change across independent visual transfer movies."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from rearrangement.features import symmetric_loss
from set_comparison.train import Comparator

MODES = ("within", "shuffled", "shared")
STEPS = 4000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(folder, s, device):
    datasets = []
    for c in range(4):
        with np.load(folder / f"{s}-{c}.npz") as z:
            datasets.append({k: z[k] for k in z.files})
    lengths = np.concatenate([v["lengths"] for v in datasets])
    valid = np.arange(lengths.max()) < lengths[..., None]
    x = np.zeros((*valid.shape, 384), dtype=np.float32)
    x[valid] = np.concatenate([d["features"] for d in datasets])
    ids = np.concatenate([d["ids"] for d in datasets])
    assert len(set(ids)) == len(ids)
    side = None
    if "occupancy" in datasets[0]:
        side = torch.as_tensor(
            np.concatenate([d["occupancy"] for d in datasets]), device=device
        )
        assert side.dtype == torch.bool and side.reshape(-1, 2, 2).sum(-1).eq(1).all()
    return (
        torch.as_tensor(x, device=device),
        torch.as_tensor(valid, device=device),
        side,
        ids,
    )


def raw(net, x, v):
    return net.set_net((net.object_net(x) * v[..., None]).sum(-2))


def delta(emb, side):
    return (emb * (0.5 - side.to(emb.dtype))[..., None]).sum(-2)


def net_from(path, device):
    net = Comparator("sum").to(device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return net


def train(data, out, seed):
    lock = json.loads(Path("scripts/cross_movie/fit-lock.json").read_text())
    for name in [*(f"{seed}-{c}.npz" for c in range(4)), f"plain{seed}-side.pt"]:
        assert sha(data / name) == lock[name]
    device = "cuda"
    x, v, side, ids = load_data(data, seed, device)
    assert len(ids) == 2048 and side.shape == (2048, 4)
    start = data / f"plain{seed}-side.pt"
    baseline = net_from(start, device)
    with torch.no_grad():
        initial = torch.cat(
            [
                delta(raw(baseline, a, b), c)
                for a, b, c in zip(
                    x.split(32), v.split(32), side.split(32), strict=True
                )
            ]
        )
        scale = initial.square().sum(-1).mean().clamp_min(1e-9)
    # Identical batches across arms, independent movies from distinct cameras.
    rng = np.random.default_rng(318010 + seed)
    cells = rng.integers(4, size=(STEPS, 16))
    partners = (cells + rng.integers(1, 4, size=cells.shape)) % 4
    pairs = np.concatenate(
        (
            cells * 512 + rng.integers(512, size=cells.shape),
            partners * 512 + rng.integers(512, size=cells.shape),
        ),
        axis=1,
    )
    idx = torch.as_tensor(pairs, device=device)
    scramble = torch.as_tensor(
        rng.choice([-1.0, 1.0], size=len(ids)), dtype=x.dtype, device=device
    )
    for j, mode in enumerate(MODES):
        net = net_from(start, device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0.01)
        for step, ix in enumerate(idx, 1):
            em = raw(net, x[ix], v[ix])
            obs = side[ix]
            loss = symmetric_loss(F.normalize(em, dim=-1), obs[:, 0] != obs[:, 2])
            if mode != "within":
                d = delta(em, obs)
                if mode == "shuffled":
                    d = d * scramble[ix, None]
                left, right = d.chunk(2)
                near = (left - right).square().sum(-1) / scale
                far = (left + right).square().sum(-1) / scale
                loss = loss + 0.25 * (near + F.relu(1 - far)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 500 == 0:
                print(
                    "transfer_step",
                    (seed * 3 + j) * STEPS + step,
                    float(loss.detach()),
                    flush=True,
                )
        torch.save(net.cpu().state_dict(), out / f"{mode}-{seed}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        train(a.data, a.out, s)
