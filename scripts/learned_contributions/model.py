"""Compare scalar/vector additive stock embeddings with a matched nonlinear set readout."""

import torch
from torch import nn
from set_comparison.train import Comparator

MODES = ("linear1", "linear32", "nonlinear1", "nonlinear32")


class Contributions(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        generator_state = torch.random.get_rng_state()
        try:
            torch.manual_seed(334710)
            self.object_net = Comparator("sum").object_net
            # A scalar output shares its first projection row with the 32-D sibling.
            torch.manual_seed(334711)
            self.hidden = (
                nn.Sequential(nn.Linear(48, 64), nn.GELU())
                if mode.startswith("nonlinear")
                else nn.Identity()
            )
            width = 64 if mode.startswith("nonlinear") else 48
            torch.manual_seed(334712)
            full = nn.Linear(width, 32, bias=False)
            self.proj = nn.Linear(width, 1 if mode.endswith("1") else 32, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(full.weight[: self.proj.out_features])
        finally:
            torch.random.set_rng_state(generator_state)
        self.register_buffer("origin", torch.zeros(48))

    @torch.no_grad()
    def center_initial(self, x, v):
        self.origin.copy_(self.object_net(x[v]).mean(0))

    def forward(self, x, v):
        per_object = self.object_net(x) - self.origin
        pooled = (per_object * v[..., None]).sum(-2)
        return self.proj(self.hidden(pooled))


def initial(mode, x, v):
    net = Contributions(mode).to(x.device)
    net.center_initial(x, v)
    return net
