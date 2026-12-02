"""Fit full-scene point sets with selective supervision on later stock photographs."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dense_motion.quantity_offset_detector import OffsetReader


class StockReader(OffsetReader):
    def __init__(self):
        super().__init__()
        self.map[0] = nn.Conv2d(9, 24, 5, 2, 2)
        self.map[-1] = nn.Conv2d(32, 12, 1)
        nn.init.zeros_(self.map[-1].bias)
        with torch.no_grad():
            self.map[-1].bias[:4] = -3
        self.up = nn.PixelShuffle(2)

    def forward(self, empty, middle, final):
        features = torch.cat((final, final - empty, final - middle), dim=1)
        return self.up(self.map(features))


def loss_for(field, marks, offsets, background):
    scores = field[:, 0]
    num_marks = marks.sum().clamp_min(1)
    positive = F.softplus(-scores)[marks].sum() / num_marks
    eligible = background & ~marks
    ranked = F.softplus(scores).masked_fill(~eligible, 0).flatten(1).sort(descending=True).values
    count = (8 * marks.sum((1, 2))).clamp_min(8).minimum(eligible.sum((1, 2)))
    active = torch.arange(ranked.shape[1], device=field.device)[None] < count[:, None]
    negative = ((ranked * active).sum(1) / count.clamp_min(1)).mean()
    error = F.smooth_l1_loss(field[:, 1:], offsets, reduction='none')
    return positive + negative + (error * marks[:, None]).sum() / (2 * num_marks)


def fit(folder, out, arms=('partial', 'mismatch', 'varied', 'fixed')):
    with np.load(folder / 'lessons.npz') as archive:
        partial, sizes = archive['partial'], archive['n']
        data = {k: torch.from_numpy(archive[k]).cuda() for k in ('images', 'films', 'masks', 'offsets', 'background')}
    rgb = data['images'].permute(0, 3, 1, 2).float() / 255
    core, supplemental = np.flatnonzero(~partial), np.flatnonzero(partial)
    out.mkdir(parents=True, exist_ok=True)
    progress = 0
    for seed in (0, 1):
        for arm in arms:
            torch.manual_seed(20400 + seed)
            rng = np.random.default_rng(20400 + seed)
            model = StockReader().cuda()
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            for step in range(2400):
                common, extra = rng.choice(core, (2, 12))
                later = rng.choice(supplemental, 12)
                idx = np.r_[common, later if arm in ('partial', 'removal', 'mismatch') else extra]
                stock = sizes[idx]
                middle = 1 + (rng.random(24) * (stock - 1)).astype(int)
                if arm == 'fixed':
                    middle = stock // 2
                flip = torch.as_tensor(rng.integers(2, size=24), device=rgb.device)
                gain = torch.as_tensor(rng.uniform(.8, 1.2, size=(24, 1, 1, 1)), dtype=rgb.dtype, device=rgb.device)
                rows = data['films']

                def view(t):
                    x = rgb[rows[idx, t]]
                    return (torch.where(flip[:, None, None, None].bool(), x.flip([-1]), x) * gain).clamp(0, 1)

                arm_index = int(arm == 'mismatch')
                marks = data['masks'][idx, arm_index, flip]
                offsets = data['offsets'][idx, arm_index, flip]
                background = data['background'][idx, flip]
                loss = loss_for(model(view(0), view(middle), view(stock)), marks, offsets, background)
                opt.zero_grad()
                loss.backward()
                opt.step()
                progress += 1
                if (step + 1) % 200 == 0:
                    print('operator_step', progress, flush=True)
            torch.save(model.cpu().state_dict(), out / f'{seed}-{arm}.pt')


if __name__ == '__main__':
    fit(Path(sys.argv[1]), Path(sys.argv[2]))
