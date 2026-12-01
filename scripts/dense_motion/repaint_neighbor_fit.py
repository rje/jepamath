"""Fit a local visual permission classifier from repeated filmed co-departures."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.binding_curves_fit import save
from dense_motion.direction_curriculum_fit import verify
from dense_motion.repaint_factorial_fit import matched_draw

ARMS=('neighborhood','distance','shuffled')
LOCK='repaint-filmed-neighbor-lock.json'


class NeighborPrior(nn.Module):
    def __init__(self,n_features=7):
        super().__init__()
        self.register_buffer('mask',torch.ones(n_features))
        self.register_buffer('mean',torch.zeros(n_features))
        self.register_buffer('scale',torch.ones(n_features))
        self.layers=nn.Sequential(nn.Linear(n_features,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,x):
        return self.layers((x-self.mean)/self.scale*self.mask).squeeze(-1)


def fit(root,out):
    verify(root,LOCK);out.mkdir(parents=True,exist_ok=True)
    for b,p in enumerate((509,511)):
        for s in (0,1):
            with np.load(root/f'{p}-{s}.npz') as z:
                x,y,shuf=[torch.from_numpy(z[key]).cuda() for key in ('x','y','shuffled')]
                table,count=z['table'],z['count']
            for a,arm in enumerate(ARMS):
                path=out/f'{p}-{s}-{arm}.pt'
                if path.exists():continue
                torch.manual_seed(602100+s);rng=np.random.default_rng(602200+s)
                net=NeighborPrior().cuda()
                net.mean.copy_(x.mean(0));net.scale.copy_(x.std(0,unbiased=False).clamp_min(.01))
                if arm=='distance':net.mask[1:]=0
                target=shuf if arm=='shuffled' else y
                optim=torch.optim.AdamW(net.parameters(),lr=.001)
                for step in range(1,2001):
                    take=matched_draw(rng,table,count,64)
                    loss=nn.functional.binary_cross_entropy_with_logits(net(x[take]),target[take])
                    optim.zero_grad(set_to_none=True);loss.backward();optim.step()
                    if step%500==0:
                        assert torch.isfinite(loss)
                        print('neighbor_step',((2*b+s)*3+a)*2000+step,p,s,arm,float(loss.detach()),flush=True)
                save(path,net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    fit(a.root,a.out)
