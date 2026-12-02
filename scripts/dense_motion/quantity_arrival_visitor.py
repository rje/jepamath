"""Learn to visit visible changes and stop from self-supervised RGB point sets."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dense_motion.quantity_offset_detector import OffsetReader, objective


class ArrivalVisitor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = OffsetReader().map[:-1]
        self.reader = nn.Sequential(
            nn.Conv2d(33, 48, 3, padding=1), nn.SiLU(),
            nn.Conv2d(48, 32, 3, dilation=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 4, 1),
        )

    def encode(self, frame, reference):
        return self.encoder(torch.cat((frame, frame - reference), dim=1))

    def forward(self, features, visited):
        fields = self.reader(torch.cat((features, visited[:, None].float()), dim=1))
        score = fields[:, 0].masked_fill(visited, -1e4)
        presence = fields[:, 3].masked_fill(visited, -1e4).amax(dim=(1, 2))
        return score, fields[:, 1:3], presence


def visitor_loss(net, features, mask, offsets, generator):
    flat = mask.flatten(1)
    count = flat.sum(1)
    u = torch.rand(len(flat), device=flat.device, generator=generator)
    length = (u * (count + 1)).long()
    order = torch.rand(flat.shape, device=flat.device, generator=generator).masked_fill(~flat, 2)
    visited = (flat & (order.argsort(dim=1).argsort(dim=1) < length[:, None])).reshape_as(mask)
    remaining = mask & ~visited
    scores, predicted_offsets, presence = net(features, visited)
    target_count = remaining.sum((1, 2))
    has_target = target_count > 0
    spatial = -(F.log_softmax(scores.flatten(1), dim=1) * remaining.flatten(1)).sum(1)
    location = (spatial / target_count.clamp_min(1)).sum() / has_target.sum().clamp_min(1)
    offset_error = F.smooth_l1_loss(predicted_offsets, offsets, reduction='none')
    regression = (offset_error * remaining[:, None]).sum() / (2 * target_count.sum().clamp_min(1))
    return F.binary_cross_entropy_with_logits(presence, has_target.float()) + location + regression


def shifted_reference(end, reference):
    starts = sorted({0, end - 2, end - 1, end})
    return starts[(starts.index(reference) + 1) % len(starts)]


def fit(data, out):
    with np.load(data / 'lessons.npz') as archive:
        frames = torch.from_numpy(archive['images']).cuda().permute(0, 1, 4, 2, 3).float() / 255
        masks = torch.from_numpy(archive['masks']).cuda()
        offsets = torch.from_numpy(archive['offsets']).cuda()
    out.mkdir(parents=True, exist_ok=True)
    progress = 0
    for seed in (0, 1):
        for arm in ('parallel', 'paired', 'shuffled'):
            torch.manual_seed(19970 + seed)
            rng = np.random.default_rng(19970 + seed)
            generator = torch.Generator(device='cuda').manual_seed(20040 + seed)
            net = (OffsetReader() if arm == 'parallel' else ArrivalVisitor()).cuda()
            optimizer = torch.optim.Adam(net.parameters(), lr=.001)
            for step in range(1000):
                group = rng.integers(len(frames), size=12)
                end = rng.integers(2, 9, size=12)
                condition = rng.integers(4, size=12)
                target = np.where(condition == 3, 0, end - condition)
                reference = [shifted_reference(int(n), int(t)) for n, t in zip(end, target)] if arm == 'shuffled' else target
                flip = torch.from_numpy(rng.integers(2, size=12)).cuda()
                gain = torch.from_numpy(rng.uniform(.8, 1.2, size=(12, 1, 1, 1)).astype('float32')).cuda()

                def view(indices):
                    x = frames[group, indices]
                    return (torch.where(flip[:, None, None, None].bool(), x.flip([-1]), x) * gain).clamp(0, 1)

                frame, start = view(end), view(reference)
                mask = masks[group, end, target, flip]
                delta = offsets[group, end, target, flip]
                if arm == 'parallel':
                    loss = objective(net(frame, start), mask, delta, torch.zeros_like(mask))
                else:
                    loss = visitor_loss(net, net.encode(frame, start), mask, delta, generator)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                progress += 1
                if (step + 1) % 100 == 0:
                    print('operator_step', progress, flush=True)
            torch.save(net.cpu().state_dict(), out / f'{seed}-{arm}.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    fit(args.data, args.out)
