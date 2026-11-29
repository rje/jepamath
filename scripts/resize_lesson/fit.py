"""Continue the same visual comparator with either moving or moving-and-resizing stocks."""

import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from inventory_static.learn import max_box
from inventory_static.model import load_nets, read, score, sha
from rearrangement.features import tokens, symmetric_loss


def schedule(steps, seed, device):
    rng = np.random.default_rng(seed)
    layouts = rng.integers(256, size=(steps, 32))
    first = rng.integers(8, size=layouts.shape)
    second = (first + rng.integers(1, 8, size=layouts.shape)) % 8
    return tuple(
        torch.as_tensor(v, device=device)
        for v in (layouts, np.stack((first, second), axis=-1))
    )


def cache(root, manifest, target, device):
    nmax = max_box(root, manifest)
    x = torch.zeros(len(manifest), 8, 3, nmax, 384, device=device)
    length = []
    for i, (fn, d) in enumerate(manifest):
        p = root / fn
        assert sha(p) == d
        with np.load(p) as z:
            raw = z["frames"].reshape(24, 128, 128, 3)
            f = tokens(np.repeat(raw[:, None], 4, axis=1), z, target).reshape(
                8, 3, -1, 384
            )
            x[i, :, :, : f.size(2)] = f
            length.append(f.size(2))
    n = torch.tensor(length, device=device)
    w = (torch.arange(nmax, device=device)[None] < n[:, None]).float() / n[:, None]
    return x, w[:, None, :, None]


def pairing(x, w, layouts, stocks, end, head):
    rows = x[layouts[:, None], stocks]
    endpoints = torch.cat((rows[:, :, 0], rows[:, :, end]), dim=1)
    return head(endpoints, w[layouts])


def run(fit, test, models, refs, out, *, lock_path=None, arms=("movement", "resizing")):
    lock = read(lock_path or Path(__file__).with_name("lock.json"))
    out.mkdir(exist_ok=True, parents=True)
    for r, k in ((fit, "fit"), (test, "test")):
        assert sha(r / "manifest.json") == lock[k]
    a, b = [read(r / "manifest.json") for r in (fit, test)]
    assert len(a) == len(b) == 256 and not ({f for f, _ in a} & {f for f, _ in b})
    for s, p in enumerate(("plain0", "plain1")):
        target, old = load_nets(refs, models, p, "cuda")
        x, w = cache(fit, a, target, "cuda")
        layouts, stocks = schedule(10000, 128643 + s, "cuda")
        al, ast = schedule(16, 128525 + s, "cuda")
        expected = torch.zeros(32, device="cuda", dtype=torch.bool)
        heads = {"original": old["true"]}
        curves = {}
        for arm, name in enumerate(arms, 1):
            model = copy.deepcopy(old["true"]).train()
            opt = torch.optim.AdamW(
                model.parameters(), lr=0.00005, weight_decay=0.01, fused=True
            )
            buf = []
            hist = []
            for i in range(10000):
                y = pairing(x, w, layouts[i], stocks[i], arm, model)
                loss = symmetric_loss(y, expected)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                buf.append(loss.detach())
                if (i + 1) % 1000 == 0:
                    hist.append(torch.stack(buf).mean().item())
                    buf.clear()
                    print(
                        "study_step", s * 20256 + (arm - 1) * 10000 + i + 1, flush=True
                    )
            model.eval()
            with torch.inference_mode():
                y = torch.stack(
                    [pairing(x, w, i, j, arm, model) for i, j in zip(al, ast)]
                )
                pred = (y[:, :, :2] @ y[:, :, 2:].transpose(-1, -2)).argmax(-1)
                acc = (pred == torch.arange(2, device="cuda")).float().mean().item()
            curves[name] = dict(loss=hist, fit_accuracy=acc)
            heads[name] = model
            torch.save(
                dict(
                    head=model.state_dict(), seed=s, arm=name, steps=10000, inputs=lock
                ),
                out / f"{p}-{name}.pt",
            )
        (out / f"{p}-fit.json").write_text(json.dumps(curves))
        del x, w
        results = {}
        for i, (fn, d) in enumerate(b):
            assert sha(test / fn) == d
            with np.load(test / fn) as z:
                v = score(z, target, heads, bool(i % 2))
            for k, value in v.items():
                results.setdefault(k, []).append(value)
            if i % 16 == 15:
                print("study_step", s * 20256 + 20000 + i + 1, flush=True)
        np.savez_compressed(
            out / f"{p}.npz", seeds=[int(Path(f).stem) for f, _ in b], **results
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("fit", "test", "models", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.fit, a.test, a.models, a.refs, a.out)
