"""Paired continuation on movement alone, with same-count foils and fresh static validation."""

import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from rearrangement.features import symmetric_loss, tokens
from inventory_static.layout import indices
from inventory_static.model import HERE, load_nets, read, score, sha


def cache_training(data, target, manifest):
    _, bank, q = indices()
    used = np.unique(np.r_[bank.ravel(), q[1].ravel()])
    remap = np.full(int(used.max()) + 1, -1)
    remap[used] = np.arange(len(used))
    lengths = []
    cache = None
    for i, (fn, digest) in enumerate(manifest):
        path = data / fn
        assert sha(path) == digest
        with np.load(path) as z:
            f = tokens(np.repeat(z["frames"][used, None], 4, 1), z, target)
        if cache is None:
            # Fixed 16x16 grid; allocate just the maximum observed box size.
            nmax = max_box(data, manifest)
            cache = f.new_zeros((len(manifest), len(used), nmax, f.size(-1)))
        cache[i, :, : f.size(1)] = f
        lengths.append(f.size(1))
    n = torch.tensor(lengths, device="cuda")
    weights = (
        torch.arange(cache.shape[-2], device="cuda")[None, :] < n[:, None]
    ).float() / n[:, None]
    return cache, weights[:, None, :, None], remap[bank], remap[q[1]]


def max_box(data, manifest):
    nmax = 0
    for f, _ in manifest:
        with np.load(data / f) as z:
            nmax = max(nmax, int(z["box"].sum()))
    return nmax


def schedule(n, bank, moved, seed, device="cuda"):
    rng = np.random.default_rng(seed)
    batch = 32
    layouts = rng.integers(0, 256, (n, batch))
    first = rng.integers(0, 8, (n, batch))
    second = (first + rng.integers(1, 8, (n, batch))) % 8
    stock = np.stack([first, second], axis=-1)
    cls, k = np.divmod(stock, 4)
    jitter = rng.integers(4, size=stock.shape)
    pos = rng.integers(4, size=stock.shape)
    views = np.concatenate([bank[cls, k, jitter], moved[cls, pos, k]], axis=-1)
    return (
        torch.from_numpy(layouts).to(device),
        torch.from_numpy(views).to(device),
        float((first // 4 == second // 4).mean()),
    )


def run(train, test, models, refs, out):
    lock = read(HERE / "movement-lock.json")
    for p, k in [(train, "train"), (test, "test")]:
        assert sha(p / "manifest.json") == lock[k]
    fit, held = [read(p / "manifest.json") for p in (train, test)]
    assert len(fit) == len(held) == 256 and set(a for a, _ in fit).isdisjoint(
        a for a, _ in held
    )
    out.mkdir(parents=True, exist_ok=True)
    flips = np.zeros(256, dtype=bool)
    rng = np.random.default_rng(126732)
    for cell in range(4):
        flips[cell * 64 + rng.permutation(64)[:32]] = True
    flips = torch.from_numpy(flips).cuda()
    for s, par in enumerate(("plain0", "plain1")):
        target, old = load_nets(refs, models, par, "cuda")
        initial = old["true"]
        heads = {"original": initial}
        history = {}
        x, w, b, m = cache_training(train, target, fit)
        layout, view, same = schedule(10000, b, m, 126342 + s)
        al, av, _ = schedule(16, b, m, 126999 + s)
        for a, name in enumerate(("true", "shuffled")):
            model = copy.deepcopy(initial).train()
            opt = torch.optim.AdamW(
                model.parameters(), lr=0.00005, weight_decay=0.01, fused=True
            )
            labels = flips if a else torch.zeros_like(flips)
            losses = []
            curve = []
            for i in range(10000):
                idx = layout[i]
                y = model(x[idx[:, None], view[i]], w[idx])
                loss = symmetric_loss(y, labels[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
                if (i + 1) % 1000 == 0:
                    val = torch.stack(losses).mean().item()
                    curve.append(val)
                    losses.clear()
                    print("study_step", s * 20256 + a * 10000 + i + 1, flush=True)
            model.eval()
            with torch.no_grad():
                z = model(x[al[:, :, None], av], w[al])
                sim = z[:, :, :2] @ z[:, :, 2:].transpose(-1, -2)
                y = torch.arange(2, device="cuda") ^ labels[al][:, :, None].long()
                acc = float((sim.argmax(-1) == y).float().mean())
            heads[name] = model
            history[name] = dict(loss=curve, independent_training_pair_accuracy=acc)
            torch.save(
                {
                    "parent": par,
                    "arm": name,
                    "steps": 10000,
                    "head": model.cpu().state_dict(),
                    "lock": lock,
                },
                out / f"{par}-{name}.pt",
            )
            model.cuda()
        del x, w
        with (out / f"{par}-fit.json").open("w") as f:
            json.dump(dict(same_count_foil_fraction=same, arms=history), f)
        allrows = {}
        for i, (fn, digest) in enumerate(held):
            p = test / fn
            assert sha(p) == digest
            with np.load(p) as z:
                r = score(z, target, heads, bool(i % 2))
            for k, v in r.items():
                allrows.setdefault(k, []).append(v)
            if i % 16 == 15:
                print("study_step", s * 20256 + 20000 + i + 1, flush=True)
        with (out / f"{par}.npz").open("wb") as f:
            np.savez_compressed(
                f, seeds=[int(Path(fn).stem) for fn, _ in held], **allrows
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("train", "test", "models", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.train, a.test, a.models, a.refs, a.out)
