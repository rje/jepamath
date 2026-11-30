"""Predict agreement with subsequently exposed RGB from two observed crops."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def model():
    return nn.Sequential(
        nn.Conv2d(6, 24, 5, stride=2, padding=2), nn.SiLU(),
        nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
        nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.SiLU(),
        nn.AdaptiveAvgPool2d((3,3)), nn.Flatten(), nn.Linear(288, 48),
        nn.SiLU(), nn.Linear(48, 1), nn.Sigmoid())


def inputs(crops, device):
    x = torch.from_numpy(crops.reshape(-1,48,48,6)).to(device).permute(0,3,1,2).float()/255
    return torch.cat((x[:,:3],x[:,:3]-x[:,3:]), dim=1).contiguous()


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    lock = json.loads(Path(__file__).with_name('shutter-completion-lock.json').read_text())
    assert all(hashlib.sha256((root/name).read_bytes()).hexdigest()==value for name,value in lock.items())
    pieces = [np.load(root/f'{c}.npz') for c in range(4)]
    ids = np.concatenate([p['ids'] for p in pieces])
    assert len(set(ids)) == len(ids) == 96 and (ids//1000000 == 404).all()
    x = inputs(np.concatenate([p['crops'] for p in pieces]), 'cuda')
    true = np.concatenate([p['quality'] for p in pieces])
    assert np.all(true[:,3::4] == 1) and np.isfinite(true).all()
    for seed in (0,1):
        shuffled = np.random.default_rng(404219+seed).permuted(true,axis=1)
        for index, (arm, arr) in enumerate([('future',true),('shuffle',shuffled)]):
            torch.manual_seed(404114+seed)
            rng=np.random.default_rng(404130+seed)
            net=model().cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.0015)
            target=torch.from_numpy(arr.ravel()).float().cuda()
            for step in range(1,1001):
                ix=rng.integers(len(x),size=96)
                image=x[ix]
                if rng.random()<.5:
                    image=image.flip((-1,))
                if rng.random()<.5:
                    image=image.flip((-2,))
                loss=nn.functional.mse_loss(net(image).flatten(),target[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step%100==0:
                    print('completion_step',2000*seed+1000*index+step,seed,arm,float(loss.detach()),flush=True)
            assert torch.isfinite(loss)
            torch.save(net.cpu().state_dict(),out/f'{seed}-{arm}.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.root,a.out)
