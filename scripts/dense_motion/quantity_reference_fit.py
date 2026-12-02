"""Train point detectors with true, shifted, or permanently empty references."""
import argparse
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_offset_detector import OffsetReader, objective


def fit(data, out):
    with np.load(data / 'lessons.npz') as archive:
        frames = torch.from_numpy(archive['images']).cuda().permute(0, 1, 4, 2, 3).float() / 255
        masks = torch.from_numpy(archive['masks']).cuda()
        offsets = torch.from_numpy(archive['offsets']).cuda()
    out.mkdir(parents=True, exist_ok=True)
    progress = 0
    for seed in (0, 1):
        for arm in ('paired', 'shuffled', 'empty'):
            torch.manual_seed(19970 + seed)
            rng = np.random.default_rng(19970 + seed)
            net = OffsetReader().cuda()
            opt = torch.optim.Adam(net.parameters(), lr=.001)
            for step in range(1000):
                endpoints = rng.integers(len(frames) * 9, size=12)
                groups, end = np.divmod(endpoints, 9)
                active = (rng.random(12) < .5) & (end > 0)
                selected = np.where(active, 1 + (rng.random(12) * end).astype(int), 0)
                target = np.zeros_like(end) if arm == 'empty' else selected
                reference = np.where(active, 1 + selected % np.maximum(end, 1), 0) if arm == 'shuffled' else target
                flip = torch.from_numpy(rng.integers(2, size=12)).cuda()
                gain = torch.from_numpy(rng.uniform(.8, 1.2, size=(12, 1, 1, 1)).astype('float32')).cuda()
                def view(indices):
                    x = frames[groups, indices]
                    return (torch.where(flip[:, None, None, None].bool(), x.flip([-1]), x) * gain).clamp(0, 1)
                mask = masks[groups, end, target, flip]
                loss = objective(net(view(end), view(reference)), mask, offsets[groups, end, target, flip], torch.zeros_like(mask))
                opt.zero_grad()
                loss.backward()
                opt.step()
                progress += 1
                if (step + 1) % 100 == 0:
                    print('operator_step', progress, flush=True)
            torch.save(net.cpu().state_dict(), out / f'{seed}-{arm}.pt')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    fit(args.data, args.out)
