"""A small learned correction from observed spatial motion energy."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from mixed_motion_train import grouped_loss

LAGS = (1, 2, 4, 8, 12, 16)
STEPS = 100000
MILESTONES = (5000, 30000, STEPS)


def motion_energy(frames):
    if frames.dtype != np.uint8 or frames.shape[1:] != (20, 128, 128, 3):
        raise ValueError("Expected 20 masked observed RGB frames")
    last = frames[:, -1].astype(np.int16)
    channels = []
    for lag in LAGS:
        diff = np.abs(last - frames[:, -1 - lag].astype(np.int16))
        cells = diff.reshape(len(frames), 16, 8, 16, 8, 3)
        channels.append(
            cells.mean(axis=(2, 4, 5), dtype=np.float32) / np.float32(255.0)
        )
    return torch.from_numpy(np.stack(channels, axis=1))


class SpatialCorrection(nn.Module):
    def __init__(self, dim, input_channels=len(LAGS)):
        super().__init__()
        layers = []
        channels = input_channels
        for dilation in (1, 2, 4):
            layers.extend(
                (
                    nn.Conv2d(channels, 8, 3, padding=dilation, dilation=dilation),
                    nn.GELU(),
                )
            )
            channels = 8
        self.features = nn.Sequential(*layers)
        self.output = nn.Linear(8, dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, grids, tokens, pooled):
        # One complete comparison group per layout. Only the chosen box patches reach the native forecast.
        b, n = grids.shape[:2]
        f = self.features(
            grids.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        )
        f = f.permute(0, 2, 3, 1).reshape(b, n, 256, 8)
        if pooled:
            correction = self.output(f.mean(2, keepdim=True))
            return correction.expand(-1, -1, tokens.shape[1], -1)
        index = tokens[:, None, :, None].expand(b, n, -1, 8)
        return self.output(f.gather(2, index))


def stack(rows, device):
    def pad(k):
        return (
            pad_sequence([r[k].transpose(0, 1) for r in rows], batch_first=True)
            .transpose(1, 2)
            .contiguous()
            .to(device)
        )

    return dict(
        grids=torch.stack([r["grids"] for r in rows]).to(device),
        moving=torch.stack([r["moving"] for r in rows]).to(device),
        tokens=pad_sequence([r["tokens"] for r in rows], batch_first=True).to(device),
        weights=pad_sequence([r["weights"] for r in rows], batch_first=True).to(device),
        base=pad("base"),
        target=pad("target"),
    )


def update(model, optimizer, train, indices, step, pooled):
    base = train["base"][indices]
    correction = model(train["grids"][indices], train["tokens"][indices], pooled)
    pred = base + correction * train["moving"][indices, :, None, None]
    loss = grouped_loss(pred, train["target"][indices], train["weights"][indices])
    optimizer.param_groups[0]["lr"] = (
        0.00003 + 0.00027 * (1 + math.cos(math.pi * (step - 1) / (STEPS - 1))) / 2
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss
