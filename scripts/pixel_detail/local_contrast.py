"""Capacity-matched refiner with an optional native-resolution contrast map."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from appearance.frames import luma

OFFSETS = (
    (-5, 0),
    (-5, 2),
    (-4, 4),
    (-2, 5),
    (0, 5),
    (2, 5),
    (4, 4),
    (5, 2),
    (5, 0),
    (5, -2),
    (4, -4),
    (2, -5),
    (0, -5),
    (-2, -5),
    (-4, -4),
    (-5, -2),
)


def contrast_channels(frames, z, device):
    ordered = frames.copy()
    ordered[:, z["hopper"]] = np.median(frames[:, z["ring"]], axis=1).astype(np.uint8)[
        :, None
    ]
    band = np.concatenate((ordered, luma(ordered)[..., None]), axis=-1)
    im = torch.from_numpy(band).to(device).permute(0, 3, 1, 2).float() / 255
    padded = F.pad(im, (5, 5, 5, 5), mode="replicate")
    height, width = im.shape[-2:]
    samples = torch.stack(
        [
            padded[:, :, 5 + y : 5 + y + height, 5 + x : 5 + x + width]
            for y, x in OFFSETS
        ],
        dim=-1,
    )
    # Match the midpoint median on an even number of surrounding samples.
    ordered = samples.sort(dim=-1).values
    residual = (im - (ordered[..., 7] + ordered[..., 8]) / 2).abs()
    return torch.cat(
        (im[:, 3:4], residual[:, 3:4], residual[:, :3].amax(1, keepdim=True)), 1
    )


class ContrastRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 2, 3, padding=1)
        )
        nn.init.zeros_(self.conv[-1].weight)
        nn.init.zeros_(self.conv[-1].bias)

    def forward(self, parent, channels, mode):
        luma = channels[:, :1]
        if mode == "neutral":
            aux = torch.zeros_like(luma)
        elif mode == "luma":
            aux = channels[:, 1:2]
        elif mode == "rgb":
            aux = channels[:, 2:3]
        else:
            raise ValueError(mode)
        return parent + self.conv(
            torch.cat((torch.tanh(parent / 4), 4 * luma - 2, 4 * aux), 1)
        )
