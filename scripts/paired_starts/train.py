"""Cross a side-trained or freshly initialized comparator with two common-mask image encoders."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cross_movie.lesson import load_data, net_from, raw, sha
from paired_emptying.train import distance
from set_comparison.train import Comparator

STARTS = ("warm", "fresh334401", "fresh334402")


def initial(data, s, name, device):
    if name == "warm":
        return net_from(data / f"plain{s}-side.pt", device)
    torch.manual_seed(int(name.removeprefix("fresh")))
    return Comparator("sum").to(device)


def run(data, out, s):
    lock = json.loads(Path("scripts/paired_starts/fit-lock.json").read_text())
    assert all(sha(data / f) == h for f, h in lock.items())
    x, v, _, ids = load_data(data, s, "cuda")
    x = x[:, 0]
    v = v[:, 0]
    with np.load(data / "trials.npz") as z:
        assert np.array_equal(ids, z["ids"])
        indices = z["indices"]
    assert indices.shape == (65536, 3)
    ix = torch.tensor(indices, device="cuda")
    rng = np.random.default_rng(333551)
    draws = torch.tensor(rng.integers(len(ix), size=(10000, 64)), device="cuda")
    uniq, inv = np.unique(indices, axis=0, return_inverse=True)
    corrupt = torch.as_tensor(
        rng.choice((-1.0, 1.0), len(uniq))[inv], dtype=x.dtype, device="cuda"
    )
    scales = {}
    for j, name in enumerate(STARTS):
        with torch.no_grad():
            h = initial(data, s, name, "cuda")
            e = torch.cat(
                [raw(h, a, b) for a, b in zip(x.split(64), v.split(64), strict=True)]
            )
            t = (0.1 * distance(e[ix[:, 0]], e[ix[:, 2]]).mean()).clamp_min(1e-9)
            scales[name] = float(t)
        for k, mode in enumerate(("shuffled", "paired")):
            h = initial(data, s, name, "cuda")
            opt = torch.optim.AdamW(h.parameters(), lr=5e-5, weight_decay=0.01)
            for step, batch in enumerate(draws, 1):
                tr = ix[batch]
                q, pos, neg = raw(h, x[tr], v[tr]).unbind(1)
                margin = (distance(q, neg) - distance(q, pos)) / t
                if mode == "shuffled":
                    margin = margin * corrupt[batch]
                loss = F.softplus(-margin).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step % 1000 == 0:
                    print(
                        "start_step",
                        ((s * 3 + j) * 2 + k) * 10000 + step,
                        float(loss.detach()),
                        flush=True,
                    )
            torch.save(h.cpu().state_dict(), out / f"{name}-{mode}-{s}.pt")
    (out / f"temperatures-{s}.json").write_text(json.dumps(scales) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        run(a.data, a.out, s)
