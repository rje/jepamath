"""Verify candidate mover locations using only two ordinary local RGB crops."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class StrokeVerifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(6, 16, 5, stride=2, padding=2), nn.GroupNorm(4,16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4,24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4,32), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3,3)), nn.Flatten(), nn.Linear(32*3*3, 1),
        )

    def forward(self, crops):
        return self.layers(crops).flatten()


def train(data, output, steps=800, device='cuda'):
    output.mkdir(parents=True,exist_ok=True)
    for seed in (0,1):
        with np.load(data/f'training-{seed}.npz') as bank:
            crops=torch.from_numpy(bank['crop']).permute(0,3,1,2).to(device)
            truth=bank['y']
        for arm_index,arm in enumerate(('paired','shuffled')):
            rng=np.random.default_rng(seed+48231)
            labels=truth if arm=='paired' else np.random.default_rng(seed+9862).permutation(truth)
            pos,neg=(np.flatnonzero(labels==value) for value in (True,False))
            torch.manual_seed(7412+seed)
            model=StrokeVerifier().to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
            target=torch.cat([torch.ones(48),torch.zeros(48)]).to(device)
            for step in range(steps):
                ix=np.r_[rng.choice(pos,48),rng.choice(neg,48)]
                x=crops[ix].float()/127.5-1
                for axis in (-1,-2):
                    if rng.integers(2):x=x.flip([axis])
                gain=torch.from_numpy(rng.uniform(.86,1.14,(len(ix),3,1,1)).astype('float32')).to(device)
                bias=torch.from_numpy(rng.uniform(-.07,.07,(len(ix),3,1,1)).astype('float32')).to(device)
                x=(x*gain.repeat(1,2,1,1)+bias.repeat(1,2,1,1)).clamp(-1,1)
                loss=F.binary_cross_entropy_with_logits(model(x),target)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
                if (step+1)%50==0 or step+1==steps:
                    print('stroke_step',(2*seed+arm_index)*steps+step+1,'loss',float(loss.detach()),flush=True)
            torch.save(model.cpu().state_dict(),output/f'{seed}-{arm}.pt')


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=800);args=p.parse_args();train(args.data,args.out,args.steps)
