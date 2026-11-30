"""Fit a small motion-supervised crop head with or without native color detail."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CompletionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(5, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x, mode):
        x = x.float() / 255
        rgb = x[:, :3]
        border = torch.cat(
            (rgb[:, :, 0], rgb[:, :, -1], rgb[:, :, 1:-1, 0], rgb[:, :, 1:-1, -1]),
            dim=2,
        )
        colors = 4 * (rgb - border.median(dim=2).values[:, :, None, None])
        if mode == "geometry":
            colors = torch.zeros_like(colors)
        return self.net(torch.cat((colors, x[:, 3:]), dim=1))[:, 0]


def train(data, out, seed, mode):
    device = torch.device("cuda")
    torch.manual_seed(75200 + seed)
    rng = np.random.default_rng(75200 + seed)
    f = data / f"fit-{seed}.npz"
    signature = hashlib.sha256(f.read_bytes()).hexdigest()
    assert (
        signature
        == json.loads(Path("scripts/pixel_detail/completion-lock.json").read_text())[
            f.name
        ]
    )
    with np.load(f) as z:
        x = torch.tensor(z["x"], device=device)
        target = torch.tensor(z["y"], dtype=torch.float32, device=device)
        rows = z["rows"]
    # Oversample hard examples, while retaining observed background and intact objects.
    pools = [
        np.flatnonzero(v)
        for v in (
            rows[:, 3] == 1,
            rows[:, 2] == -1,
            (rows[:, 2] >= 0) & (rows[:, 3] == 0),
        )
    ]
    assert all(len(v) for v in pools)
    model = CompletionHead().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(1, 1201):
        ix = np.concatenate(
            [rng.choice(p, n) for p, n in zip(pools, (16, 12, 20), strict=True)]
        )
        y = target[ix]
        logits = model(x[ix], mode)
        prob = logits.sigmoid()
        dice = (2 * (prob * y).sum((1, 2)) + 1) / (prob.sum((1, 2)) + y.sum((1, 2)) + 1)
        loss = F.binary_cross_entropy_with_logits(logits, y) + (1 - dice).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(
                "completion_step",
                (seed * 2 + (mode == "appearance")) * 1200 + step,
                flush=True,
            )
    torch.save(
        dict(
            seed=seed,
            mode=mode,
            fit_sha=signature,
            steps=step,
            model=model.cpu().state_dict(),
        ),
        out / f"completion-{seed}-{mode}.pt",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in (0, 1):
        for mode in ("geometry", "appearance"):
            train(args.data, args.out, seed, mode)
