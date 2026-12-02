"""Train full-set, deranged-set, and newest-only point detectors from RGB lessons."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dense_motion.quantity_real_vote_fit import VoteReader


class OffsetReader(VoteReader):
    def __init__(self):
        super().__init__()
        self.map[-1] = nn.Conv2d(32, 3, 1)
        nn.init.zeros_(self.map[-1].bias)
        with torch.no_grad():
            self.map[-1].bias[0] = -3

    def forward(self, image, empty):
        return self.map(torch.cat((image, image - empty), dim=1))


def objective(output, mask, offsets, ignore):
    logits = output[:, 0]
    positive = F.softplus(-logits)[mask].sum() / mask.sum().clamp_min(1)
    ranked = F.softplus(logits).masked_fill(ignore | mask, 0).flatten(1).sort(descending=True).values
    count = (8 * mask.sum((1, 2))).clamp_min(8)
    slots = torch.arange(ranked.shape[1], device=logits.device)[None] < count[:, None]
    negative = ((ranked * slots).sum(1) / count).mean()
    delta = F.smooth_l1_loss(output[:, 1:], offsets, reduction='none')
    regression = (delta * mask[:, None]).sum() / (2 * mask.sum().clamp_min(1))
    return positive + negative + regression


def fit(data, out):
    with np.load(data / 'lessons.npz') as archive:
        records = {k: torch.from_numpy(archive[k]).cuda() for k in archive.files}
    images = records['images'].permute(0, 3, 1, 2).float() / 255
    empties = records['empty'].permute(0, 3, 1, 2).float() / 255
    out.mkdir(parents=True, exist_ok=True)
    progress = 0
    for seed in (0, 1):
        for arm in ('full', 'shuffle', 'newest'):
            torch.manual_seed(19970 + seed)
            rng = np.random.default_rng(19970 + seed)
            model = OffsetReader().cuda()
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            for step in range(1000):
                idx = torch.from_numpy(rng.integers(len(images), size=12)).cuda()
                flip = torch.from_numpy(rng.integers(2, size=12)).cuda()
                gain = torch.from_numpy(rng.uniform(.8, 1.2, size=(12, 1, 1, 1)).astype('float32')).cuda()
                def augment(values):
                    batch = values[idx]
                    return (torch.where(flip[:, None, None, None].bool(), batch.flip([-1]), batch) * gain).clamp(0, 1)
                target = records['shuffle'][idx] if arm == 'shuffle' else idx
                mask = records['latest' if arm == 'newest' else 'masks'][target, flip]
                offsets = records['last_offsets' if arm == 'newest' else 'offsets'][target, flip]
                ignore = records['masks'][idx, flip] & ~mask if arm == 'newest' else torch.zeros_like(mask)
                loss = objective(model(augment(images), augment(empties)), mask, offsets, ignore)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                progress += 1
                if (step + 1) % 100 == 0:
                    print('operator_step', progress, flush=True)
            torch.save(model.cpu().state_dict(), out / f'{seed}-{arm}.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    fit(args.data, args.out)
