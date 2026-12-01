"""Fit material and geometric neighbor priors and a motion head on disjoint banks."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dense_motion.binding_curves_fit import save
from dense_motion.constant_area_fit import PairReader
from dense_motion.direction_curriculum_fit import verify
from dense_motion.repaint_neighbor_fit import NeighborPrior

HEADS = ('geometry', 'material', 'movement')
LOCK = 'repaint-folded-teaching-lock.json'


def make_head(name):
    if name == 'movement':
        return PairReader()
    net = NeighborPrior(n_features=9)
    if name == 'geometry':
        net.mask[7:] = 0
    return net


def fit(root, out):
    verify(root, LOCK)
    out.mkdir(parents=True, exist_ok=True)
    for bank_index, panel in enumerate((612, 614)):
        for seed in (0, 1):
            for i, name in enumerate(HEADS):
                dest = out / f'{panel}-{seed}-{name}.pt'
                if dest.exists():
                    continue
                target = 'active' if name == 'movement' else 'possible'
                with np.load(root / f'{panel}-{seed}-{target}.npz') as z:
                    x, y = [torch.from_numpy(z[k]).cuda() for k in ('x','y')]
                    count = z['count']
                starts = count.cumsum() - count
                torch.manual_seed(612100 + seed)
                rng = np.random.default_rng(612200 + seed)
                net = make_head(name).cuda()
                center = net.center if name == 'movement' else net.mean
                center.copy_(x.mean(0))
                net.scale.copy_(x.std(0, unbiased=False).clamp_min(.01))
                optim = torch.optim.AdamW(net.parameters(), lr=.001)
                for step in range(1, 4001):
                    layout = rng.integers(len(count), size=96)
                    idx = starts[layout] + (rng.random(96) * count[layout]).astype(int)
                    loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx]), y[idx])
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    optim.step()
                    if step % 500 == 0:
                        assert torch.isfinite(loss)
                        print('folded_step', ((2*bank_index+seed)*3+i)*4000+step,
                              panel, seed, name, float(loss.detach()), flush=True)
                save(dest, net.state_dict())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    fit(args.root, args.out)
