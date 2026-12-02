"""Learn locations of individual objects within a queried region of visual change."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.quantity_offset_detector import OffsetReader, objective


class RegionReader(OffsetReader):
    def __init__(self):
        super().__init__()
        self.map[0] = nn.Conv2d(10, 24, 5, 2, 2)

    def forward(self, empty, middle, final, region):
        return self.map(torch.cat([final, final - middle, final - empty, region[:, None]], dim=1))


def fit(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(folder / 'lessons.npz') as archive:
        multi = archive['multi']
        data = {k: torch.from_numpy(archive[k]).cuda() for k in archive.files if k != 'multi'}
    images = data['images'].permute(0, 3, 1, 2).float() / 255
    positive, other = np.flatnonzero(multi), np.flatnonzero(~multi)
    progress = 0
    for seed in (0, 1):
        for arm, name in enumerate(('full', 'one', 'random')):
            torch.manual_seed(20380 + seed)
            rng = np.random.default_rng(20380 + seed)
            model = RegionReader().cuda()
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            for step in range(2400):
                idx = np.r_[rng.choice(positive, 12), rng.choice(other, 12)]
                film, label = data['index'][idx].T
                empty, mid, end = data['films'][film].T
                region = data['regions'][film] == label[:, None, None]
                flip = torch.as_tensor(rng.integers(2, size=24), device=images.device)
                gain = torch.as_tensor(rng.uniform(.8, 1.2, size=(24, 1, 1, 1)), dtype=images.dtype, device=images.device)

                def augmented(ids):
                    rgb = images[ids]
                    return (torch.where(flip[:, None, None, None].bool(), rgb.flip([-1]), rgb) * gain).clamp(0, 1)

                region = torch.where(flip[:, None, None].bool(), region.flip([-1]), region).float()
                field = model(augmented(empty), augmented(mid), augmented(end), region)
                targets = data['masks'][idx, arm, flip]
                offsets = data['offsets'][idx, arm, flip]
                loss = objective(field, targets, offsets, torch.zeros_like(targets))
                opt.zero_grad()
                loss.backward()
                opt.step()
                progress += 1
                if (step + 1) % 200 == 0:
                    print('operator_step', progress, flush=True)
            torch.save(model.cpu().state_dict(), out / f'{seed}-{name}.pt')


if __name__ == '__main__':
    fit(Path(sys.argv[1]), Path(sys.argv[2]))
