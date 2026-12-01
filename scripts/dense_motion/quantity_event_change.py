"""Learn one signed change from each visually completed transfer."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class EventChange(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Sequential(nn.Linear(16,32), nn.SiLU(), nn.Linear(32,1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, start, events, observed):
        change = self.readout(events).squeeze(-1)
        return start + (change * observed).sum(-1)


def arrays(data, seed, arm, device):
    events, present, start, target = data
    x = torch.as_tensor(events[:,seed], device=device)
    if arm == 'blind':
        x = x.clone()
        x.unflatten(-1,(4,4))[...,2:] = 0
    y = torch.as_tensor(target[:,seed], dtype=torch.float32, device=device)
    if arm == 'shuffled':
        rng = np.random.default_rng(77011+seed)
        flips = rng.integers(0,2,(len(x),x.shape[1]//2)).repeat(2,axis=1)
        permutation = np.arange(x.shape[1])[None,:] ^ flips
        y = y.gather(1,torch.as_tensor(permutation,device=device))
    return x, torch.as_tensor(present,device=device), torch.as_tensor(start[:,seed],dtype=torch.float32,device=device), y


def fit(studies, seed, arm, varied, offset, dest):
    device = torch.device('cuda')
    torch.manual_seed(40981+seed)
    batches = torch.Generator(device=device).manual_seed(90176+seed)
    rates = np.random.default_rng(62039+seed)
    groups = {key:arrays(data,seed,arm,device) for key,data in studies.items()}
    reader = EventChange().to(device)
    optimizer = torch.optim.AdamW(reader.parameters(),lr=.001,weight_decay=.001)
    for step in range(1,3001):
        group = 'ordinary'
        if step%8 == 1:
            group = 'higher'
        if step%16 == 3:
            group = 'zero'
        x,present,start,y = groups[group]
        i = torch.randint(len(x),(64,),device=device,generator=batches)
        j = torch.randint(x.shape[1],(64,),device=device,generator=batches)
        k = int(rates.integers(5)) if varied else 2
        prediction = reader(start[i,j],x[i,j,k],present[i,j,k])
        loss = F.smooth_l1_loss(prediction,y[i,j])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step%500 == 0:
            print('update_step',offset+step,seed,arm,float(loss.item()),flush=True)
    torch.save(reader.state_dict(),dest/f'{arm}{seed}.pt')


def main():
    parser = ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    studies = {}
    for name,n,cases in [('ordinary',1024,4),('higher',128,4),('zero',128,2)]:
        with np.load(args.data/(name+'.npz')) as f:
            events,mask,start,target = [f[k] for k in ('x','mask','start','target')]
        assert events.shape[:4] == (n,2,cases,5) and events.shape[-1] == 16
        assert mask.shape == (n,cases,5,events.shape[-2]) and np.isfinite(events).all()
        assert start.shape == target.shape == (n,2,cases)
        studies[name] = events,mask,start,target
    offset = 0
    for condition in ('ordinary','varied'):
        dest = args.output/condition
        dest.mkdir(exist_ok=True,parents=True)
        for seed in (0,1):
            for arm in ('paired','shuffled','blind'):
                fit(studies,seed,arm,condition=='varied',offset,dest)
                offset += 3000
    (args.output/'fit.json').write_text(json.dumps(dict(steps_per_fit=3000, fits=12))+'\n')


if __name__ == '__main__':
    main()
