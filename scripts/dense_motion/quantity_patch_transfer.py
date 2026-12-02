"""Mix real change pairs with matched four-panel compositions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_offset_detector import OffsetReader, objective


def assemble(tiles, panels, active):
    def stitch(values):
        batch = values.shape[0]
        return values.reshape(batch, 2, 2, 64, 64, 3).permute(0, 5, 1, 3, 2, 4).reshape(batch, 3, 128, 128).float() / 255
    after = tiles[panels, 1]
    before = tiles[panels, (~active).long()]
    return stitch(after), stitch(before)


def fit(data, out):
    with np.load(data / 'pairs.npz') as f:
        frames = torch.from_numpy(f['images']).cuda().permute(0, 1, 4, 2, 3).float() / 255
        real_masks = torch.from_numpy(f['masks']).cuda()
        real_offsets = torch.from_numpy(f['offsets']).cuda()
        lengths, table_groups = f['length'], int(f['table_groups'])
    with np.load(data / 'mosaics.npz') as f:
        choices, wrong = f['choices'], f['wrong']
        tiles = torch.from_numpy(f['tiles']).cuda()
        panels = torch.from_numpy(f['panels']).long().cuda()
        active = torch.from_numpy(f['active']).cuda()
        mosaic_masks = torch.from_numpy(f['masks']).cuda()
        mosaic_offsets = torch.from_numpy(f['offsets']).cuda()
    out.mkdir(parents=True, exist_ok=True)
    progress = 0
    for seed in (0, 1):
        for arm in ('composed', 'shuffled'):
            torch.manual_seed(19970 + seed)
            rng = np.random.default_rng(19970 + seed)
            mosaic_rng = np.random.default_rng(2012 + seed)
            net = OffsetReader().cuda()
            opt = torch.optim.Adam(net.parameters(), lr=.001)
            for step in range(4000):
                table = rng.integers(table_groups, size=12)
                floor = rng.integers(table_groups, len(lengths), size=12)
                groups = np.where(rng.random(12) < .5, floor, table)
                end = 2 + (rng.random(12) * (lengths[groups] - 2)).astype(int)
                change = rng.integers(3, size=12)
                flip = torch.from_numpy(rng.integers(2, size=12)).cuda()
                gain = torch.from_numpy(rng.uniform(.8, 1.2, size=(12, 1, 1, 1)).astype('float32')).cuda()
                if mosaic_rng.random() < .25:
                    ix = choices[mosaic_rng.integers(len(choices), size=12), mosaic_rng.integers(2, size=12)]
                    frame, start = assemble(tiles, panels[ix], active[ix])
                    target = wrong[ix] if arm == 'shuffled' else ix
                    mask, delta = mosaic_masks[target, flip], mosaic_offsets[target, flip]
                else:
                    frame, start = frames[groups, end], frames[groups, end - change]
                    mask = real_masks[groups, end, change, flip]
                    delta = real_offsets[groups, end, change, flip]

                def augment(x):
                    return (torch.where(flip[:, None, None, None].bool(), x.flip([-1]), x) * gain).clamp(0, 1)

                loss = objective(net(augment(frame), augment(start)), mask, delta, torch.zeros_like(mask))
                opt.zero_grad()
                loss.backward()
                opt.step()
                progress += 1
                if (step + 1) % 200 == 0:
                    print('operator_step', progress, flush=True)
            torch.save(net.cpu().state_dict(), out / f'{seed}-{arm}.pt')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    fit(args.data, args.out)
