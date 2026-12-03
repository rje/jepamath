"""Teach source motion at sparse, RGB-derived marks in physical camera recordings."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dense_motion.quantity_sweep_student import SweepReader, objective
from dense_motion.quantity_three_lesson import load_bank


def sparse_logits(output, xy):
    movement = output[:, 0, 1]
    h, w = movement.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=xy.device), torch.arange(w, device=xy.device), indexing='ij')
    centers = torch.stack((x, y), dim=-1) * 8 + 4
    distance = ((centers - xy[:, None, None]) ** 2).sum(-1).flatten(1)
    allowed = distance <= 8**2
    allowed.scatter_(1, distance.argmin(1, keepdim=True), True)
    return movement.flatten(1).masked_fill(~allowed, -torch.inf).amax(1)


class CameraPairs:
    def __init__(self, path, device):
        with np.load(path) as z:
            self.rgb = torch.from_numpy(z['rgb']).permute(0, 3, 1, 2).to(device)
            self.pair = z['pair']
            self.xy = torch.from_numpy(z['xy']).to(device)
            self.labels = torch.from_numpy(z['label']).float().to(device)
            shard, labels = z['shard'], z['label']
        self.groups = [
            [np.flatnonzero((shard == s) & (labels == flag)) for s in np.unique(shard[labels == flag])]
            for flag in (False, True)
        ]

    def sample(self, rng):
        rows = [rng.choice(groups[j]) for groups in self.groups for j in rng.integers(len(groups), size=8)]
        a, b = self.pair[rows].T
        return self.rgb[a], self.rgb[b], self.xy[rows], self.labels[rows]


def fit(data, out, steps, device):
    sweep, sweep_marks, _ = load_bank(data / 'replay.npz', device)
    separate, separate_marks, _ = load_bank(data / 'mixed.npz', device)
    views, view_marks, _ = load_bank(data / 'arm-views.npz', device)
    cameras = CameraPairs(data / 'real.npz', device)
    out.mkdir(exist_ok=True, parents=True)
    for seed in (0, 1):
        for arm_index, arm in enumerate(('faithful', 'shuffled')):
            rng = np.random.default_rng(31865 + seed)
            shuffle = np.random.default_rng(11722 + seed)
            torch.manual_seed(41860 + seed)
            model = SweepReader().to(device)
            model.load_state_dict(torch.load(data / f'{seed}-variable.pt', weights_only=True, map_location=device))
            opt = torch.optim.AdamW(model.parameters(), lr=.0001, weight_decay=.002)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
            for step in range(steps):
                a = rng.integers(len(sweep), size=3)
                b = rng.integers(len(separate), size=3)
                k = rng.integers(len(views), size=6)
                pose = rng.integers(1, 3, size=6)
                early, late, xy, labels = cameras.sample(rng)
                opening = torch.cat((sweep[a, 0], separate[b, 0], views[k, 0], early))
                current = torch.cat((sweep[a, -1], separate[b, -1], views[k, pose], late))
                movie = torch.stack((opening, opening, opening, current, current), dim=1).float() / 127.5 - 1
                marks = torch.cat((sweep_marks[a], separate_marks[b], view_marks[k]))
                for axis, dim, width in ((0, -1, 320), (1, -2, 180)):
                    if rng.integers(2):
                        movie = movie.flip((dim,))
                        marks[..., axis] = width - 1 - marks[..., axis]
                        xy[:, axis] = width - 1 - xy[:, axis]
                gain = movie.new_tensor(rng.uniform(.87, 1.13, (len(movie), 1, 3, 1, 1)))
                bias = movie.new_tensor(rng.uniform(-.07, .07, (len(movie), 1, 3, 1, 1)))
                pred = model((movie * gain + bias).clamp(-1, 1))
                if arm == 'shuffled':
                    labels = labels[shuffle.permutation(len(labels))]
                local = F.binary_cross_entropy_with_logits(sparse_logits(pred[12:], xy), labels)
                loss = objective(pred[:12], marks) + local
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                schedule.step()
                if (step + 1) % 50 == 0 or step + 1 == steps:
                    print('departure_step', (2 * seed + arm_index) * steps + step + 1,
                          float(loss.detach()), float(local.detach()), flush=True)
            torch.save(model.cpu().state_dict(), out / f'{seed}-{arm}.pt')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=750)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    fit(args.data, args.out, args.steps, args.device)
