"""Train a main-tray comparator from the side-tray pixels in a closed video."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from rearrangement.features import symmetric_loss
from set_comparison.train import Comparator, objects, embed


def cache(data, rows, enc, det):
    seq = []
    swaps = []
    for name in rows:
        with np.load(data / name) as z:
            frames = z["frames"]
            assert frames.shape == (4, 128, 128, 3)
            side = z["hopper"]
            fg = (abs(frames.astype(np.int16) - z["empty"]).max(-1) > 10)[:, side]
            occupied = fg.sum(1) >= 8
            assert occupied[0] != occupied[1] and occupied[2] != occupied[3]
            swaps.append(occupied[0] != occupied[2])
            # Erase the teacher's side observation before feature extraction.
            main = frames.copy()
            main[:, side] = np.median(z["empty"][z["ring"]], axis=0).astype(np.uint8)
            seq.extend(objects(main, z, enc, det))
    n = torch.tensor([len(v) for v in seq], device=seq[0].device)
    x = pad_sequence(seq, batch_first=True)
    valid = torch.arange(x.shape[1], device=x.device) < n[:, None]
    return (
        x.reshape(len(rows), 4, *x.shape[-2:]),
        valid.reshape(len(rows), 4, -1),
        torch.tensor(swaps, device=x.device),
    )


def train(x, v, side, seed, out, steps=10000):
    rng = np.random.default_rng(267191 + seed)
    shape = (steps, 32)
    data = [
        rng.integers(len(x), size=shape),
        rng.integers(2, size=shape),
        rng.integers(2, size=shape),
        rng.integers(2, size=shape),
    ]
    layouts, first, last, noise = [torch.as_tensor(u, device=x.device) for u in data]
    order = torch.stack([first, 1 - first, 2 + last, 3 - last], -1)
    permutation = first != last
    correct = side[layouts] ^ permutation
    outcomes = {}
    for j, (name, target) in enumerate(
        (("side", correct), ("sequence", permutation), ("shuffled", noise.bool()))
    ):
        torch.manual_seed(218939 + seed)
        h = Comparator("sum").to(x.device)
        opt = torch.optim.AdamW(h.parameters(), lr=0.00005, weight_decay=0.01)
        for step, (l, i, t) in enumerate(zip(layouts, order, target, strict=True), 1):
            em = h(x[l[:, None], i], v[l[:, None], i])
            loss = symmetric_loss(em, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 1000 == 0:
                print(
                    "reservoir_step",
                    (seed * 3 + j) * steps + step,
                    float(loss.detach()),
                    flush=True,
                )
        with torch.no_grad():
            em = embed(h, (x, v))
            metric = em[:, :2] @ em[:, 2:].transpose(1, 2)
            margin = metric[:, :, 0] - metric[:, :, 1]
            direction = 1 - 2 * side.long()
            aligned = margin * torch.stack([direction, -direction], 1)
            outcomes[name] = float(((aligned > 0) + 0.5 * (aligned == 0)).mean())
        torch.save(h.state_dict(), out / f"plain{seed}-{name}.pt")
    return outcomes


def run(data, out, device):
    out.mkdir(exist_ok=True, parents=True)
    lock = read(Path(__file__).with_name("lock.json"))
    assert all(sha(data / n) == h for n, h in lock.items())
    rows = read(data / "rows.json")
    assert len(set(rows)) == len(rows) == 2048
    for seed in (0, 1):
        enc = patch_encoder(data, seed, lock, device)
        det = Detector().to(device).eval()
        det.load_state_dict(
            torch.load(
                data / f"plain{seed}-wide.pt", weights_only=True, map_location=device
            )["detector"]
        )
        x, v, side = cache(data, rows, enc, det)
        assert side.sum().item() * 2 == len(rows)
        fit = train(x, v, side, seed, out)
        np.savez_compressed(out / f"fit-{seed}.npz", ids=rows, **fit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
