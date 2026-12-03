"""Learn a distinct ending cell for each visually identified starting object."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dense_motion.quantity_sweep_student import SweepReader


@torch.no_grad()
def frozen_features(reader, movies):
    both = torch.cat((movies, movies.flip((1,))), dim=0)
    hidden = reader.encoder(both.flatten(1, 2))
    for layer in reader.context:
        hidden = hidden + layer(hidden)
    logits = reader.readout(hidden)
    features = torch.cat((hidden, logits), dim=1)
    return torch.stack(features.chunk(2), dim=1), torch.stack(logits.chunk(2), dim=1)


class DestinationQuery(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(70, 32)
        self.key = nn.Conv2d(70, 32, 1)
        self.salience = nn.Conv2d(70, 1, 1)
        self.geometry = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, features, logits, starts, appearance):
        b, _, _, height, width = features.shape
        # The base reader localizes points on a grid of 8 native pixels per cell.
        src_cells = (starts / 8).floor().long()
        ix = src_cells[..., 1].clamp(0, height-1) * width + src_cells[..., 0].clamp(0, width-1)
        at_source = features[:, 0].flatten(2).gather(2, ix[:, None].expand(-1, 70, -1)).transpose(1, 2)
        estimate = logits[:, 0, 4:6].flatten(2).gather(2, ix[:, None].expand(-1, 2, -1)).transpose(1, 2)
        y, x = torch.meshgrid(torch.arange(height, device=starts.device), torch.arange(width, device=starts.device), indexing='ij')
        grid = torch.stack((x, y), dim=-1).reshape(1, -1, 2)
        end_xy = (grid + logits[:, 1, 2:4].flatten(2).transpose(1, 2).sigmoid()) * 8
        delta = (end_xy[:, None] - starts[:, :, None]) / 160.
        reverse = logits[:, 1, 4:6].flatten(2).transpose(1, 2)[:, None]
        geometry = torch.cat((delta, delta - estimate[:, :, None], delta + reverse), dim=-1)
        queries = self.query(at_source if appearance else torch.zeros_like(at_source))
        keys = self.key(features[:, 1]).flatten(2)
        scores = (queries @ keys) / np.sqrt(32.) + self.salience(features[:, 1]).flatten(2)
        scores = scores + self.geometry(geometry).squeeze(-1)
        legal = (end_xy[..., 0] < 320) & (end_xy[..., 1] < 180)
        return scores.masked_fill(~legal[:, None], -1.e4), end_xy


def fit(data, output, steps=700, device='cuda'):
    output.mkdir(parents=True, exist_ok=True)
    with np.load(data/'mixed.npz') as source:
        films = torch.from_numpy(source['rgb']).permute(0, 1, 4, 2, 3).to(device)
        marks = torch.from_numpy(source['marks']).to(device)
    for seed in (0, 1):
        reader = SweepReader().to(device).eval()
        reader.load_state_dict(torch.load(data/f'{seed}-mixed.pt', weights_only=True, map_location=device))
        for arm_index, arm in enumerate(('geometry', 'appearance')):
            torch.manual_seed(seed+1841)
            rng = np.random.default_rng(seed+2489)
            head = DestinationQuery().to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.001)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0002)
            for step in range(steps):
                batch = rng.integers(len(marks), size=12)
                xy = marks[batch]
                features, logits = frozen_features(reader, films[batch].float()/127.5-1)
                scores, _ = head(features, logits, xy[:, 0], arm == 'appearance')
                cell = (xy[:, 1]/8).long()
                targets = cell[..., 1]*logits.shape[-1] + cell[..., 0]
                ce = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), reduction='none').reshape_as(targets)
                moving = (xy[:, 1]-xy[:, 0]).norm(dim=-1)>12
                loss = (ce*moving).sum()/moving.sum().clamp_min(1) + (ce*(~moving)).sum()/(~moving).sum().clamp_min(1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                schedule.step()
                if (step+1)%50==0 or step+1==steps:
                    print('query_step', (2*seed+arm_index)*steps+step+1, 'loss', float(loss.detach()), flush=True)
            torch.save(head.cpu().state_dict(), output/f'{seed}-{arm}.pt')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=700)
    a=p.parse_args()
    fit(a.data,a.out,a.steps)
