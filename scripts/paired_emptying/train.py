"""Learn to match initial stocks using correspondence from later paired departures."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cross_movie.lesson import load_data, net_from, raw, sha


def distance(a, b):
    return (a - b).square().sum(-1)


def train(data, out, s, repeat_schedules=False):
    lock = json.loads(Path("scripts/paired_emptying/fit-lock.json").read_text())
    for k in [*(f"{s}-{i}.npz" for i in range(4)), "trials.npz", f"plain{s}-side.pt"]:
        assert sha(data / k) == lock[k]
    x, v, _, ids = load_data(data, s, "cuda")
    x = x[:, 0]
    v = v[:, 0]
    with np.load(data / "trials.npz") as z:
        assert np.array_equal(ids, z["ids"])
        ix = torch.as_tensor(z["indices"], device="cuda")
    assert ix.shape == (65536, 3)
    path = data / f"plain{s}-side.pt"
    # Preserve the initial published schedules exactly for direct replay.
    original = 321711 + s
    if repeat_schedules:
        arms = [("paired", value) for value in (321712 - s, 333551, 333552)]
    else:
        arms = [("shuffled", original), ("paired", original)]
    with torch.no_grad():
        frozen = net_from(path, "cuda")
        e = torch.cat(
            [raw(frozen, a, b) for a, b in zip(x.split(64), v.split(64), strict=True)]
        )
        temp = (0.1 * distance(e[ix[:, 0]], e[ix[:, 2]]).mean()).clamp_min(1e-9)
    for j, (mode, schedule) in enumerate(arms):
        rng = np.random.default_rng(schedule)
        indices = rng.integers(len(ix), size=(10000, 64))
        draws = torch.as_tensor(indices, device="cuda")
        if mode == "shuffled":
            uniq, inv = np.unique(ix.cpu().numpy(), axis=0, return_inverse=True)
            corrupt = torch.as_tensor(
                rng.choice((-1.0, 1.0), len(uniq))[inv], dtype=x.dtype, device="cuda"
            )
        net = net_from(path, "cuda")
        opt = torch.optim.AdamW(net.parameters(), lr=5e-5, weight_decay=0.01)
        for step, batch in enumerate(draws, 1):
            trip = ix[batch]
            q, same, other = raw(net, x[trip], v[trip]).unbind(1)
            margin = (distance(q, other) - distance(q, same)) / temp
            if mode == "shuffled":
                margin = margin * corrupt[batch]
            loss = F.softplus(-margin).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 1000 == 0:
                print(
                    "paired_step",
                    (s * len(arms) + j) * 10000 + step,
                    float(loss.detach()),
                    flush=True,
                )
        torch.save(
            net.cpu().state_dict(),
            out
            / (
                f"{mode}-{s}-schedule{schedule}.pt"
                if repeat_schedules
                else f"{mode}-{s}.pt"
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--repeat-schedules", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        train(a.data, a.out, s, a.repeat_schedules)
