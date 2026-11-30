"""Fit visual correspondence on detected object sets and test cross-family group matching."""

import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid
from inventory_static.model import read, sha
from palette_transfer.components import masks
from rearrangement.features import symmetric_loss
from resize_lesson.fit import schedule


@torch.no_grad()
def objects(frames, z, enc, det, *, reference=False):
    grid = frame_grid(view(frames, "gray"), z, enc)
    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
    if reference:
        fg = (np.abs(frames.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
    else:
        fg = (det(grid).sigmoid()[:, 0].cpu().numpy() >= 0.5) & keep
    return region_features(grid, (masks(plane, not reference) for plane in fg))


def region_features(grid, partitions):
    sets = []
    for i, pieces in enumerate(partitions):
        if not len(pieces):
            sets.append(grid.new_empty((0, 384)))
            continue
        # Region averages use how many pixels of each patch belong to that one object.
        weight = pieces.reshape(-1, 16, 8, 16, 8).sum((2, 4)).reshape(len(pieces), 256)
        w = torch.as_tensor(weight, device=grid.device, dtype=grid.dtype)
        features = (w / w.sum(1, keepdim=True)) @ grid[i].reshape(256, 384)
        sets.append(features)
    return sets


def cache(data, rows, panel, enc, det):
    vectors = []
    stock_shape = (8, 2) if panel == "fit" else (5, 2)
    for name, _ in rows:
        with np.load(data / name) as z:
            imgs = z["frames"][:, [0, 2]] if panel == "fit" else z["frames"]
            vectors.extend(objects(imgs.reshape(-1, 128, 128, 3), z, enc, det))
    sizes = torch.as_tensor([len(v) for v in vectors], device=vectors[0].device)
    x = pad_sequence(vectors, batch_first=True)
    valid = torch.arange(x.shape[1], device=x.device)[None, :] < sizes[:, None]
    return x.reshape(len(rows), *stock_shape, *x.shape[1:]), valid.reshape(
        len(rows), *stock_shape, valid.shape[-1]
    )


class Comparator(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.object_net = nn.Sequential(
            nn.Linear(384, 96), nn.GELU(), nn.Linear(96, 48)
        )
        self.set_net = nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, x, valid):
        pooled = (self.object_net(x) * valid[..., None]).sum(-2)
        if self.mode == "mean":
            pooled = pooled / valid.sum(-1, keepdim=True).clamp_min(1)
        return F.normalize(self.set_net(pooled), dim=-1)


@torch.no_grad()
def embed(head, cache):
    x, w = cache
    return torch.cat(
        [head(a, b) for a, b in zip(x.split(16), w.split(16), strict=True)]
    )


def bank_margins(a, b):
    # a and b have five examples of each of two quantities within each layout group.
    d = 1 - torch.einsum("licf,ljdf->licjd", a, b)
    means = d.mean(-2)
    return means[..., 1] - means[..., 0]


def tally_margins(a, b):
    d = (a[:, :, :, None, None] - b[:, None, None, :, :]).abs().float().mean(-2)
    return d[..., 1] - d[..., 0]


def fitting_accuracy(emb):
    # Compare each start with its own ending and every other ending in that layout.
    d = 1 - torch.einsum("lif,ljf->lij", emb[:, :, 0], emb[:, :, 1])
    true = d.diagonal(dim1=1, dim2=2)[:, :, None]
    side = torch.arange(8, device=d.device)
    same = side[:, None] // 4 == side[None, :] // 4
    hit = (true < d).float() + 0.5 * (true == d)
    return [
        float(hit[:, same & ~torch.eye(8, device=d.device, dtype=torch.bool)].mean()),
        float(hit[:, ~same].mean()),
    ]


def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    parts = []
    for panel, expected in [("fit", 256), ("dominant", 128), ("dispersed", 128)]:
        f = data / (panel + ".json")
        assert sha(f) == lock[f.name]
        rows = read(f)
        assert len({r[0] for r in rows}) == len(rows) == expected and all(
            sha(data / n) == h for n, h in rows
        )
        parts.append(rows)
    assert len({Path(n).stem for rows in parts for n, _ in rows}) == 512
    out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        enc = patch_encoder(data, s, lock, device)
        det = Detector().to(device).eval()
        f = data / f"plain{s}-wide.pt"
        assert sha(f) == lock[f.name]
        det.load_state_dict(
            torch.load(f, map_location=device, weights_only=True)["detector"]
        )
        fit, left, right = [
            cache(data, rows, k, enc, det)
            for rows, k in zip(parts, ["fit", "dominant", "dispersed"], strict=True)
        ]
        x, valid = fit
        lc, rc = left[1].sum(-1), right[1].sum(-1)
        arrays = dict(
            left_ids=[int(Path(n).stem) for n, _ in parts[1]],
            right_ids=[int(Path(n).stem) for n, _ in parts[2]],
            fit_counts=valid.sum(-1).cpu().numpy(),
            left_counts=lc.cpu().numpy(),
            right_counts=rc.cpu().numpy(),
            tally=torch.stack((tally_margins(lc, rc), tally_margins(rc, lc)), dim=1)
            .cpu()
            .numpy(),
        )
        layouts, stocks = schedule(10000, 128643 + s, device)
        zeros = torch.zeros(32, device=device, dtype=torch.bool)
        shuffled = torch.as_tensor(
            np.random.default_rng(219513 + s).integers(2, size=(10000, 32)),
            device=device,
            dtype=torch.bool,
        )
        for idx, arm in enumerate(("sum", "mean", "shuffled")):
            torch.manual_seed(218939 + s)
            head = Comparator("mean" if arm == "mean" else "sum").to(device)

            def record(label):
                a, b = embed(head, left), embed(head, right)
                arrays[label] = (
                    torch.stack((bank_margins(a, b), bank_margins(b, a)), dim=1)
                    .cpu()
                    .numpy()
                )
                arrays[label + "_fit"] = fitting_accuracy(embed(head, fit))

            if arm != "shuffled":
                record("initial_" + arm)
            opt = torch.optim.AdamW(head.parameters(), lr=0.00005, weight_decay=0.01)
            for i, (lay, stock) in enumerate(zip(layouts, stocks, strict=True)):
                both = head(x[lay[:, None], stock], valid[lay[:, None], stock])
                y = torch.cat((both[:, :, 0], both[:, :, 1]), 1)
                loss = symmetric_loss(y, shuffled[i] if arm == "shuffled" else zeros)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if (i + 1) % 1000 == 0:
                    print(
                        "set_step",
                        (s * 3 + idx) * 10000 + i + 1,
                        float(loss.detach()),
                        flush=True,
                    )
            record(arm)
            torch.save(head.state_dict(), out / f"plain{s}-{arm}.pt")
        np.savez_compressed(out / f"plain{s}.npz", **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
