"""Fit a shared binary state reader to real sink photographs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def model():
    layers = []
    channels = 3
    for width in (16, 32, 48):
        layers.extend([nn.Conv2d(channels, width, 3, stride=2, padding=1), nn.ReLU()])
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(48*4, 1))


def pixels(array, device):
    return torch.as_tensor(array, device=device).permute(0, 3, 1, 2).float().div(255)


def fit(images, truth, seed, shuffled, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    target = np.random.default_rng(seed+71).permutation(truth) if shuffled else truth
    groups = [np.flatnonzero(target==y) for y in (0, 1)]
    labels = torch.tensor([0.]*8+[1.]*8, device=images.device)
    net = model().to(images.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        ids = np.concatenate([rng.choice(group,8) for group in groups])
        batch = images[ids]
        scale = torch.rand(16, 1, 1, 1, device=batch.device)*.24+.88
        shift = torch.rand_like(scale)*.24-.12
        batch = ((batch-.5)*scale+.5+shift).clamp(0,1)
        err = loss(net(batch)[:,0], labels)
        opt.zero_grad()
        err.backward()
        opt.step()
    with torch.no_grad():
        fitted = (net(images)[:,0]>0).cpu().numpy()
    return net, dict(loss=float(err.detach()), correct=int((fitted==target).sum()), n=len(target))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=400)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data = np.load(args.data/'source.npz')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    summary = {}
    for seed in (0,1):
        for arm,name in enumerate(('full','rim')):
            images = pixels(data['x'][:,arm],device)
            for shuffled in (False,True):
                key = f"{seed}-{name}-{'shuffle' if shuffled else 'aligned'}"
                net,summary[key] = fit(images,data['y'],seed,shuffled,args.steps)
                torch.save(net.cpu().state_dict(),args.out/(key+'.pt'))
                print('operator_step',len(summary)*args.steps,flush=True)
    (args.out/'fit.json').write_text(json.dumps(summary,indent=2)+'\n')
