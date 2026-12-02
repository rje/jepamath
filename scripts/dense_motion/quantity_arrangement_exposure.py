"""Compare one versus four placements per otherwise identical visual experience."""
import sys
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_partial_stock_fit import StockReader, loss_for
from dense_motion.quantity_region_competition import object_loss


def load_experiences(base, varied, device):
    with np.load(base / 'lessons.npz') as source:
        core = np.flatnonzero(~source['partial'])
        rendered = np.flatnonzero(source['partial'])
        ns = source['n']
        images = [source['images']]
        core_films = source['films'][core]
        film_ids = [source['films'][rendered, :7]]
        masks = torch.from_numpy(source['masks'][core, 0]).to(device)
        shifts = torch.from_numpy(source['offsets'][core, 0]).to(device)
        background = torch.from_numpy(source['background'][core]).to(device)
    with np.load(base / 'regions.npz') as source:
        regions = [source['regions']]
        offsets = [source['offsets']]
    count = len(images[0])
    for version in (1, 2, 3):
        with np.load(varied / f'arrangement-{version}.npz') as source:
            ids = source['films']
            assert np.array_equal((ids >= 0).sum(1), ns[rendered] + 1)
            film_ids.append(np.where(ids < 0, -1, ids + count))
            images.append(source['images'])
            count += len(images[-1])
            regions.append(source['regions'])
            offsets.append(source['offsets'])
    return dict(images=torch.from_numpy(np.concatenate(images)).to(device).permute(0,3,1,2),
                films=np.stack(film_ids), core_films=core_films, core_n=ns[core], n=ns[rendered],
                masks=masks, shifts=shifts, background=background,
                regions=torch.from_numpy(np.stack(regions)).to(device),
                offsets=torch.from_numpy(np.stack(offsets)).to(device))


def step_loss(net, data, rng, placement_rng, arm):
    device = data['images'].device
    template = rng.integers(len(data['n']),size=12)
    photo = rng.choice(len(data['core_n']),12)
    n = np.r_[data['core_n'][photo],data['n'][template]]
    mid = 1+(rng.random(24)*(n-1)).astype(int)
    flip = torch.as_tensor(rng.integers(2,size=24),device=device)
    gain = torch.as_tensor(rng.uniform(.8,1.2,(24,1,1,1)),device=device,dtype=torch.float32)
    variants = placement_rng.integers(4,size=12)
    if arm == 'fixed':
        variants.fill(0)
    photos = data['core_films'][photo]
    films = data['films'][variants,template]
    def frame(times):
        first = photos[np.arange(12),times[:12]]
        second = films[np.arange(12),times[12:]]
        rgb = data['images'][np.r_[first,second]].float()/255
        return (torch.where(flip[:,None,None,None].bool(),rgb.flip([-1]),rgb)*gain).clamp(0,1)
    field = net(frame(np.zeros_like(n)),frame(mid),frame(n))
    real = loss_for(field[:12],data['masks'][photo,flip[:12]],
                    data['shifts'][photo,flip[:12]],data['background'][photo,flip[:12]])
    selected = flip[12:].bool()
    bags = data['regions'][variants,template]
    bags = torch.where(selected[:,None,None],bags.flip([-1]),bags)
    offsets = data['offsets'][variants,template].float()
    mirrored = offsets.flip([-1]).clone()
    mirrored[:,1] = .5-mirrored[:,1]
    offsets = torch.where(selected[:,None,None,None],mirrored,offsets)
    return .5*(real+object_loss(field[12:],bags,offsets,True))


def fit(base, varied, output):
    data = load_experiences(base,varied,'cuda')
    output.mkdir(parents=True,exist_ok=True)
    progress = 0
    for seed in (0,1):
        for arm in ('fixed','varied'):
            torch.manual_seed(20500+seed)
            rng = np.random.default_rng(20500+seed)
            placement_rng = np.random.default_rng(87200+seed)
            net = StockReader().cuda()
            optimizer = torch.optim.Adam(net.parameters(),lr=.001)
            for step in range(1,9601):
                loss = step_loss(net,data,rng,placement_rng,arm)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                progress += 1
                if step%200 == 0:
                    print('operator_step',progress,flush=True)
                if step in (2400,9600):
                    torch.save(net.state_dict(),output/f'{seed}-{arm}-{step}.pt')


if __name__ == '__main__':
    fit(*map(Path,sys.argv[1:]))
