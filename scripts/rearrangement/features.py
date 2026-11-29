"""Frozen native target features and a shared learned distance between two inventories."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD


@torch.inference_mode()
def tokens(frames, z, target):
    device = next(target.parameters()).device
    patches = np.flatnonzero(z["box"])
    ids = torch.as_tensor(7 * 256 + patches, device=device)
    empty = z["empty"]
    blank = empty if empty.ndim == 3 else empty[0]
    fill = np.median(blank[z["ring"]], axis=0).astype(np.uint8)
    out = []
    for start in range(0, len(frames), 16):
        arr = frames[start : start + 16].copy()
        arr[..., z["hopper"], :] = fill
        x = torch.zeros(len(arr), 3, 32, 128, 128, device=device)
        x[:, :, -4:] = (
            torch.from_numpy(arr).to(device).permute(0, 4, 1, 2, 3).float() / 255
        )
        x = (x - x.new_tensor(IMAGENET_MEAN)[None, :, None, None, None]) / x.new_tensor(
            IMAGENET_STD
        )[None, :, None, None, None]
        y = target(x, ids.expand(len(x), -1)).float()
        out.append(F.layer_norm(y, (384,)))
    return torch.cat(out)


def endpoints(z, target):
    movies = z["queries"]
    if movies.shape != (2, 16, 128, 128, 3):
        raise ValueError("Unexpected movie geometry")
    return tokens(np.concatenate([movies[:, :4], movies[:, -4:]], axis=0), z, target)


class Comparison(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 64))

    def forward(self, x, weights):
        return F.normalize((self.patch(x) * weights).sum(-2), dim=-1)


def symmetric_loss(embeddings, swaps):
    start, end = embeddings.split(2, dim=1)
    logits = (start @ end.transpose(1, 2)) / 0.07
    labels = torch.arange(2, device=start.device) ^ swaps.long()[:, None]
    return (
        F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        + F.cross_entropy(logits.transpose(1, 2).reshape(-1, 2), labels.flatten())
    ) / 2
