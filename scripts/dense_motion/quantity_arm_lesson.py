"""Teach paired frame comparisons with matched block targets and varied arm visibility."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_sweep_student import SweepReader, objective
from dense_motion.quantity_three_lesson import load_bank


def fit(data, output, steps=1500, device='cuda'):
    output.mkdir(exist_ok=True, parents=True)
    sweep, sweep_marks, _ = load_bank(data / 'replay.npz', device)
    separate, separate_marks, _ = load_bank(data / 'mixed.npz', device)
    views, view_marks, _ = load_bank(data / 'arm-views.npz', device)
    for seed in (0, 1):
        for arm_index, arm in enumerate(('clear', 'variable')):
            rng = np.random.default_rng(31780 + seed)
            pose_rng = np.random.default_rng(703518 + seed)
            torch.manual_seed(48201 + seed)
            net = SweepReader().to(device)
            net.load_state_dict(torch.load(data / f'{seed}-mixed.pt', map_location=device, weights_only=True))
            optimizer = torch.optim.AdamW(net.parameters(), lr=.0003, weight_decay=.002)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00004)
            for step in range(steps):
                a = rng.integers(len(sweep), size=3)
                b = rng.integers(len(separate), size=3)
                k = rng.integers(len(views), size=6)
                pose = pose_rng.integers(1, 3, size=6) if arm == 'variable' else np.ones(6, dtype=int)
                opening = torch.cat((sweep[a, 0], separate[b, 0], views[k, 0]))
                current = torch.cat((sweep[a, -1], separate[b, -1], views[k, pose]))
                x = torch.stack((opening, opening, opening, current, current), dim=1).float() / 127.5 - 1
                marks = torch.cat((sweep_marks[a], separate_marks[b], view_marks[k]))
                for axis, dim, width in ((0, -1, 320), (1, -2, 180)):
                    if rng.integers(2):
                        x = x.flip((dim,))
                        marks[..., axis] = width - 1 - marks[..., axis]
                gain = torch.tensor(rng.uniform(.87, 1.13, (12, 1, 3, 1, 1)), device=device, dtype=x.dtype)
                bias = torch.tensor(rng.uniform(-.07, .07, (12, 1, 3, 1, 1)), device=device, dtype=x.dtype)
                loss = objective(net((x * gain + bias).clamp(-1, 1)), marks)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                schedule.step()
                if (step + 1) % 50 == 0 or step + 1 == steps:
                    print('arm_step', (2 * seed + arm_index) * steps + step + 1, float(loss.detach()), flush=True)
            torch.save(net.cpu().state_dict(), output / f'{seed}-{arm}.pt')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    fit(args.data, args.out)
