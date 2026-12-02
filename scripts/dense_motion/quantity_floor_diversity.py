"""Train matched parallel arrival detectors with and without new real layouts."""
import argparse
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_offset_detector import OffsetReader, objective


def fit(data, out):
    with np.load(data / 'pairs.npz') as archive:
        frames = torch.from_numpy(archive['images']).cuda().permute(0, 1, 4, 2, 3).float() / 255
        masks = torch.from_numpy(archive['masks']).cuda()
        offsets = torch.from_numpy(archive['offsets']).cuda()
        lengths, wrong = archive['length'], archive['wrong']
        table_groups = int(archive['table_groups'])
    out.mkdir(parents=True, exist_ok=True)
    progress = 0
    for seed in (0, 1):
        for arm in ('table', 'mixed', 'shuffled'):
            torch.manual_seed(19970 + seed)
            rng = np.random.default_rng(19970 + seed)
            model = OffsetReader().cuda()
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            for step in range(4000):
                table = rng.integers(table_groups, size=12)
                floor = rng.integers(table_groups, len(lengths), size=12)
                use_floor = rng.random(12) < .5
                groups = table if arm == 'table' else np.where(use_floor, floor, table)
                end = 2 + (rng.random(12) * (lengths[groups] - 2)).astype(int)
                change = rng.integers(3, size=12)
                target = wrong[groups] if arm == 'shuffled' else groups
                flip = torch.from_numpy(rng.integers(2, size=12)).cuda()
                gain = torch.from_numpy(rng.uniform(.8, 1.2, size=(12, 1, 1, 1)).astype('float32')).cuda()

                def view(index):
                    x = frames[groups, index]
                    return (torch.where(flip[:, None, None, None].bool(), x.flip([-1]), x) * gain).clamp(0, 1)

                mask = masks[target, end, change, flip]
                delta = offsets[target, end, change, flip]
                pred = model(view(end), view(end-change))
                loss = objective(pred, mask, delta, torch.zeros_like(mask))
                opt.zero_grad()
                loss.backward()
                opt.step()
                progress += 1
                if (step + 1) % 200 == 0:
                    print('operator_step', progress, flush=True)
            torch.save(model.cpu().state_dict(), out / f'{seed}-{arm}.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    fit(args.data, args.out)
