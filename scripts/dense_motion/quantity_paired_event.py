"""Teach event identity from matched video, and fit category values to filmed reveals."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dense_motion.quantity_event_change import arrays


class EventCategory(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(16,32), nn.SiLU(), nn.Linear(32,3))
        self.values = nn.Parameter(torch.zeros(3))

    def readout(self, events):
        return self.values[self.classifier(events).argmax(-1)].unsqueeze(-1)


def fit(data, seed, arm, dest, offset):
    device = torch.device('cuda')
    torch.manual_seed(40981+seed)
    batches = torch.Generator(device=device).manual_seed(90176+seed)
    rates = np.random.default_rng(62039+seed)
    net = EventCategory().to(device)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    groups = {}
    for group,(examples,classes) in data.items():
        x,mask,start,target = arrays(examples,seed,arm,device)
        # Each fully observed training clip contains one completed movement.
        assert mask.shape[-1]==1 and mask.all()
        observed = torch.as_tensor(classes,dtype=torch.long,device=device)
        visual = observed
        if arm=='visual_shuffled':
            rng = np.random.default_rng(80879+seed)
            flips = rng.integers(0,2,(len(x),x.shape[1]//2)).repeat(2,axis=1)
            ix = torch.as_tensor(np.arange(x.shape[1])[None,:]^flips,device=device)
            visual = observed.gather(1,ix[...,None].expand_as(observed))
        groups[group] = x.squeeze(-2),start,target,observed,visual
    for step in range(1,3001):
        group = 'ordinary'
        if step%8==1:
            group = 'higher'
        if step%16==3:
            group = 'zero'
        x,start,y,observed,visual = groups[group]
        i = torch.randint(len(x),(64,),device=device,generator=batches)
        j = torch.randint(x.shape[1],(64,),device=device,generator=batches)
        k = int(rates.integers(5))
        logits = net.classifier(x[i,j,k])
        identity_loss = F.cross_entropy(logits,visual[i,j,k])
        # Hold the numerical teaching relationship fixed when only identity labels are shuffled.
        forecast = start[i,j] + net.values[observed[i,j,k]]
        loss = identity_loss + F.smooth_l1_loss(forecast,y[i,j])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step%500==0:
            print('update_step',offset+step,seed,arm,float(loss.item()),flush=True)
    torch.save(net.state_dict(),dest/f'{arm}{seed}.pt')


def main():
    parser=ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    groups={}
    for name,n,cases in [('ordinary',1024,4),('higher',128,4),('zero',128,2)]:
        with np.load(args.data/(name+'.npz')) as f:
            x,mask,start,target,categories=[f[k] for k in ('x','mask','start','target','categories')]
        assert categories.shape==(n,cases,5) and x.shape==(n,2,cases,5,1,16)
        assert np.all((categories>=0)&(categories<3))
        groups[name]=((x,mask,start,target),categories)
    offset=0
    for seed in (0,1):
        for arm in ('paired','blind','shuffled','visual_shuffled'):
            fit(groups,seed,arm,args.dest,offset)
            offset+=3000
    (args.dest/'fit.json').write_text(json.dumps(dict(steps_per_fit=3000,fits=8))+'\n')


if __name__=='__main__':
    main()
