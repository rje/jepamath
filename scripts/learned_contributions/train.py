"""Train all planned readout architectures on unchanged visually labelled stock triads."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cross_movie.lesson import load_data, sha
from learned_contributions.model import initial, MODES
from paired_emptying.train import distance


def training_masks(v, ids, folder):
    if folder is None:
        return MODES, {"shuffled": v, "paired": v}
    lock = json.loads(
        Path("scripts/learned_contributions/grounded-lock.json").read_text()
    )
    path = folder / "regions.npz"
    assert sha(path) == lock[path.name]
    with np.load(path) as z:
        assert np.array_equal(ids, z["ids"])
        masks = {
            k: torch.tensor(z[k], device=v.device) for k in ("supported", "matched")
        }
    assert all(
        a.dtype == torch.bool and a.shape == v.shape and not (a & ~v).any()
        for a in masks.values()
    )
    assert torch.equal(masks["supported"].sum(-1), masks["matched"].sum(-1))
    return ("linear1", "nonlinear32"), {
        "raw": v,
        **masks,
        "shuffled": masks["supported"],
    }


def run(data, out, s, mask_folder=None):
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
    modes, masks = training_masks(v, ids, mask_folder)
    for i, name in enumerate(modes):
        with torch.no_grad():
            net = initial(name, x, v)
            e = net(x, v)
            temp = (0.1 * distance(e[ix[:, 0]], e[ix[:, 2]]).mean()).clamp_min(1e-9)
            scales[name] = float(temp)
        for j, (lesson, train_mask) in enumerate(masks.items()):
            net = initial(name, x, v)
            opt = torch.optim.AdamW(net.parameters(), lr=5e-5, weight_decay=0.01)
            for step, batch in enumerate(draws, 1):
                idx = ix[batch]
                a, b, c = net(x[idx], train_mask[idx]).unbind(1)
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
                        ((s * len(modes) + i) * len(masks) + j) * 10000 + step,
                        float(loss.detach()),
                        flush=True,
                    )
            torch.save(net.cpu().state_dict(), out / f"{name}-{lesson}-{s}.pt")
    (out / f"temperatures-{s}.json").write_text(json.dumps(scales) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mask-folder", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        run(a.data, a.out, s, a.mask_folder)
