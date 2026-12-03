"""Learn whether two marked locations belong to one object from witnessed births."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class RelationReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(3, 24, 5, padding=2), nn.GroupNorm(4, 24), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 40, 3, padding=1), nn.GroupNorm(5, 40), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(40, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 3)),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, rgb):
        return self.head(self.image(rgb)).flatten()


def train(data, out):
    bank = np.load(data / 'pairs.npz')
    device = torch.device('cuda')
    images = torch.from_numpy(bank['rgb']).to(device).permute(0, 3, 1, 2)
    labels = torch.from_numpy(bank['labels']).to(device, dtype=torch.float32)
    groups = bank['groups']
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    progress = 0
    for seed in (0, 1):
        shuffle = np.arange(len(groups))
        rng = np.random.default_rng(18041 + seed)
        for group in np.unique(groups):
            ids = np.flatnonzero(groups == group)
            shuffle[ids] = rng.permutation(ids)
        for arm in ('faithful', 'shuffle'):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = RelationReader().to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            targets = labels if arm == 'faithful' else labels[torch.from_numpy(shuffle).to(device)]
            for step in range(2400):
                idx = torch.randint(len(images), (96,), device=device)
                x = images[idx].float() / 255
                flip = torch.rand(96, 1, 1, 1, device=device) < .5
                x = torch.where(flip, x.flip((-2, -1)), x)
                gain = .85 + .30 * torch.rand(96, 3, 1, 1, device=device)
                offset = .06 * (torch.rand(96, 3, 1, 1, device=device) - .5)
                x = (x * gain + offset).clamp(0, 1)
                loss = F.binary_cross_entropy_with_logits(model(x), targets[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                progress += 1
                if progress % 100 == 0:
                    print('operator_step', progress, 'loss', float(loss.detach()), flush=True)
            torch.save(model.cpu().state_dict(), out / f'{seed}-{arm}.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    train(args.data, args.out)
