"""Fit true visual, structure-only, and shuffled motion link heads on identical sampled links."""

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from motion_affinity.model import Affinity


def run(data, out, s):
    lock = json.loads(Path("scripts/motion_affinity/fit-lock.json").read_text())
    for p, h in lock.items():
        assert hashlib.sha256((data / p).read_bytes()).hexdigest() == h
    groups = [[] for _ in range(3)]
    for c in range(4):
        with np.load(data / f"{s}-{c}.npz") as z:
            for i, g in enumerate(groups):
                g.append(z[str(i)])
    pools = [np.concatenate(g) for g in groups]
    lengths = [len(g) for g in pools]
    x = torch.as_tensor(np.concatenate(pools), device="cuda")
    assert x.shape[1] == 35 and x.dtype == torch.uint8
    y = torch.cat(
        [torch.full((n,), float(i == 0), device="cuda") for i, n in enumerate(lengths)]
    )
    rng = np.random.default_rng(356889)
    # Fixed random targets with the same 50/50 marginal as the balanced lesson batches.
    random_y = torch.as_tensor(
        np.concatenate([rng.permutation(np.arange(n) % 2) for n in lengths]),
        device="cuda",
        dtype=y.dtype,
    )
    offsets = np.cumsum([0, *lengths])
    batches = np.concatenate(
        [
            rng.integers(offsets[i], offsets[i + 1], (4000, n))
            for i, n in enumerate((128, 64, 64))
        ],
        1,
    )
    draws = torch.tensor(batches, device="cuda")
    for j, mode in enumerate(("structure", "shuffled", "visual")):
        torch.manual_seed(356028 + s)
        net = Affinity().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        for step, ix in enumerate(draws, 1):
            pred = net(x[ix], mode == "structure")
            target = (random_y if mode == "shuffled" else y)[ix]
            loss = F.binary_cross_entropy_with_logits(pred, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 1000 == 0:
                print(
                    "affinity_step",
                    (s * 3 + j) * 4000 + step,
                    float(loss.detach()),
                    flush=True,
                )
        torch.save(net.cpu().state_dict(), out / f"{mode}-{s}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        run(a.data, a.out, s)
