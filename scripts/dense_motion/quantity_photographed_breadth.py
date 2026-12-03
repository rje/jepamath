"""Compare two photographic identity banks with matched layouts and RGB lessons."""
from pathlib import Path
import sys

import numpy as np
import torch

from dense_motion.quantity_arrangement_exposure import step_loss
from dense_motion.quantity_partial_stock_fit import StockReader


def load_bank(base, folder, arm, device):
    with np.load(base/'lessons.npz') as archive:
        core = np.flatnonzero(~archive['partial'])
        orig = archive['films'][core]
        needed = np.unique(orig[orig >= 0])
        core_images = archive['images'][needed]
        core_films = np.where(orig < 0, -1, np.searchsorted(needed, orig))
        data = dict(core_films=core_films, core_n=archive['n'][core])
        for key, source in [('masks','masks'), ('shifts','offsets'), ('background','background')]:
            a = archive[source][core]
            if key != 'background':
                a = a[:,0]
            data[key] = torch.from_numpy(a).to(device)
    with np.load(folder/(arm+'.npz')) as archive:
        ids = archive['films']
        data['n'] = (ids >= 0).sum(1)-1
        data['films'] = np.where(ids < 0, -1, ids + len(core_images))[None]
        for key in ('regions','offsets'):
            data[key] = torch.from_numpy(archive[key][None]).to(device)
        images = np.concatenate([core_images, archive['images']])
    data['images'] = torch.from_numpy(images).to(device).permute(0,3,1,2)
    return data


def fit(base, bank, output, arms=("narrow", "broad")):
    output.mkdir(parents=True, exist_ok=True)
    progress = 0
    for arm in arms:
        data = load_bank(base, bank, arm, 'cuda')
        for seed in (0,1):
            torch.manual_seed(20500+seed)
            net = StockReader().cuda()
            paths = {s:output/f'{seed}-{arm}-{s}.pt' for s in (2400,9600)}
            if all(p.exists() for p in paths.values()):
                for path in paths.values():
                    state = torch.load(path,map_location='cpu',weights_only=True)
                    net.load_state_dict(state)
                    if not all(t.isfinite().all() for t in state.values()):
                        raise ValueError(f'Nonfinite values in {path.name}')
                progress += 9600
                print('operator_step',progress,flush=True)
                continue
            rng = np.random.default_rng(20500+seed)
            placement = np.random.default_rng(87200+seed)
            opt = torch.optim.Adam(net.parameters(), lr=.001)
            for step in range(1,9601):
                loss = step_loss(net, data, rng, placement, 'fixed')
                opt.zero_grad()
                loss.backward()
                opt.step()
                progress += 1
                if step%200 == 0:
                    print('operator_step',progress,flush=True)
                if step in paths:
                    temp = paths[step].with_suffix('.partial')
                    torch.save(net.state_dict(),temp)
                    temp.replace(paths[step])
        del data

if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    for name in ("base", "bank", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--arm", choices=("narrow", "broad"), action="append")
    args = parser.parse_args()
    fit(args.base, args.bank, args.output, args.arm or ("narrow", "broad"))
