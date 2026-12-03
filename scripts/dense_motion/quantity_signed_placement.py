"""Fit proposal utilities to video-derived placement targets and matched controls."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn

def network(width):
    return nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),
                         nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))

def fit(folder,dest,steps=600,device='cuda'):
    with np.load(folder/'train.npz') as z:
        x=torch.as_tensor(z['x'],device=device);labels=torch.as_tensor(z['y'],device=device)
    mean=x.mean(0);std=x.std(0).clamp_min(.01)
    x=((x-mean)/std).clamp(-8,8)
    dest.mkdir(exist_ok=True,parents=True)
    for seed in (0,1):
        for index,arm in enumerate(('aligned','shuffled')):
            torch.manual_seed(7908+seed);rng=np.random.default_rng(4310+seed)
            model=network(x.shape[1]).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.003)
            y=labels[seed+1 if index else 0]
            for step in range(steps):
                ids=torch.as_tensor(rng.integers(len(x),size=256),device=device)
                loss=nn.functional.mse_loss(model(x[ids])[:,0],y[ids])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if (step+1)%50==0:print('operator_step',(2*seed+index)*steps+step+1,'loss',loss.item(),flush=True)
            torch.save(dict(state=model.cpu().state_dict(),mean=mean.cpu(),std=std.cpu()),dest/f'{seed}-{arm}.pt')

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path);cli.add_argument('dest',type=Path)
    args=cli.parse_args();fit(args.folder,args.dest)
