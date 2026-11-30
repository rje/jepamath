"""Train all planned readout architectures on unchanged visually labelled stock triads."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cross_movie.lesson import load_data, sha
from learned_contributions.model import initial, MODES
from paired_emptying.train import distance


def run(data, out, s):
    lock = json.loads(Path("scripts/paired_starts/fit-lock.json").read_text())
    assert all(sha(data / f) == h for f, h in lock.items())
    x, v, _, ids = load_data(data, s, "cuda")
    x = x[:, 0]
    v = v[:, 0]
    with np.load(data / "trials.npz") as z:
        assert np.array_equal(z["ids"], ids)
        ix = torch.tensor(z["indices"], device="cuda")
    rng = np.random.default_rng(333551)
    draws = torch.tensor(rng.integers(len(ix), size=(10000, 64)), device="cuda")
    uniq, inv = np.unique(ix.cpu().numpy(), axis=0, return_inverse=True)
    signs = torch.as_tensor(
        rng.choice((-1.0, 1.0), len(uniq))[inv], dtype=x.dtype, device="cuda"
    )
    scales = {}
    for i, name in enumerate(MODES):
        with torch.no_grad():
            net = initial(name, x, v)
            e = net(x, v)
            temp = (0.1 * distance(e[ix[:, 0]], e[ix[:, 2]]).mean()).clamp_min(1e-9)
            scales[name] = float(temp)
        for j, lesson in enumerate(("shuffled", "paired")):
            net = initial(name, x, v)
            opt = torch.optim.AdamW(net.parameters(), lr=5e-5, weight_decay=0.01)
            for step, batch in enumerate(draws, 1):
                idx = ix[batch]
                a, b, c = net(x[idx], v[idx]).unbind(1)
                margin = (distance(a, c) - distance(a, b)) / temp
                if lesson == "shuffled":
                    margin = margin * signs[batch]
                loss = F.softplus(-margin).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step % 1000 == 0:
                    print(
                        "contribution_step",
                        ((s * 4 + i) * 2 + j) * 10000 + step,
                        float(loss.detach()),
                        flush=True,
                    )
            torch.save(net.cpu().state_dict(), out / f"{name}-{lesson}-{s}.pt")
    (out / f"temperatures-{s}.json").write_text(json.dumps(scales) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        run(a.data, a.out, s)
