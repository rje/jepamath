"""Native-resolution classifier of whether two pixels belong to one moving piece."""

from torch import nn


class Affinity(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(35, 48), nn.GELU(), nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1)
        )

    def forward(self, features, structural=False):
        x = features.float() / 255
        if structural:
            x = x.clone()
            x[..., :27] = 0
        return self.layers(x).squeeze(-1)
